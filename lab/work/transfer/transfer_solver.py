"""Infer sparse donor combinations and a flexible, bounded one-dimensional link."""

from itertools import combinations, combinations_with_replacement

import numpy as np

from adaptive_compiler import compile_task as frozen_compile, tanh_fit
from compiler import PAIRS, donor_values, emit
from transfer_model import predict


def regression(design, response, penalty):
    transposed = design.swapaxes(1, 2)
    return np.linalg.solve(transposed @ design + np.diag(penalty), transposed @ response)


def candidates(values, target, groups):
    z = values[:, groups].transpose(1, 0, 2)
    p = z.shape[2]
    ones = np.ones((*z.shape[:2], 1))
    linear = np.concatenate([z, ones], axis=2)
    lhs, rhs = np.asarray(list(combinations_with_replacement(range(p), 2))).T
    quadratic = np.concatenate([linear, z[..., lhs] * z[..., rhs]], axis=2)
    w_linear = regression(linear, target, [1e-7] * (p + 1))
    w_quad = regression(quadratic, target, [1e-7] * quadratic.shape[2])
    mse_linear = np.square(linear @ w_linear - target).mean(axis=(1, 2))
    mse_quad = np.square(quadratic @ w_quad - target).mean(axis=(1, 2))
    top_linear = np.argsort(mse_linear, kind="stable")[:8]
    top_quad = np.argsort(mse_quad, kind="stable")[:8]
    keep = np.union1d(top_linear, top_quad)
    matrices = np.zeros((len(z), p, p))
    multipliers = np.where(lhs == rhs, 1.0, 0.5)
    matrices[:, lhs, rhs] = w_quad[:, p + 1:, 0] * multipliers
    matrices[:, rhs, lhs] = matrices[:, lhs, rhs]
    z = z[keep]
    eigenvalues, vectors = np.linalg.eigh(matrices[keep])
    axis = vectors[np.arange(len(z)), :, np.abs(eigenvalues).argmax(axis=1)]
    linear_direction = w_linear[keep, :p, 0]
    quadratic_gradient = w_quad[keep, :p, 0] + 2 * (matrices[keep] @ z.mean(axis=1)[..., None])[..., 0]
    directions = np.stack([linear_direction, axis, quadratic_gradient], axis=1)
    scores = np.einsum("bnp,bsp->bsn", z, directions)
    directions = directions / np.maximum(scores.std(axis=2, keepdims=True), 1e-5)
    offsets = -np.einsum("bp,bsp->bs", z.mean(axis=1), directions)
    starts = np.concatenate([directions, offsets[..., None]], axis=2)
    return linear, w_linear[:, :, 0], mse_linear, groups[keep], z, starts


def features(index, degree, algebraic):
    if algebraic:
        denominator = np.sqrt(1 + index ** 2)
        bounded = index / denominator
        derivative = denominator ** -3
    else:
        bounded = np.tanh(index)
        derivative = 1 - bounded ** 2
    values = [np.ones_like(bounded), bounded]
    slopes = [np.zeros_like(bounded), np.ones_like(bounded)]
    for _ in range(2, degree + 1):
        values.append(2 * bounded * values[-1] - values[-2])
        slopes.append(2 * values[-2] + 2 * bounded * slopes[-1] - slopes[-2])
    return np.stack(values, axis=2), np.stack(slopes, axis=2) * derivative[..., None]


def fit_flexible(z, starts, response, degree, algebraic):
    # Two initial length scales per direction address narrow and wide links.
    count, _, p = z.shape
    starts = (starts[:, :, None, :] * np.array([0.75, 1.5])[None, None, :, None])
    starts = starts.reshape(-1, p + 1, 1)
    z = np.repeat(z, len(starts) // count, axis=0)
    z = np.concatenate([z, np.ones((*z.shape[:2], 1))], axis=2)
    degree_penalty = np.array([0.0, 0.0, 0.002, 0.012, 0.035])[:degree + 1]
    penalty = np.r_[np.repeat(0.001, p + 1), degree_penalty]
    basis, _ = features((z @ starts)[:, :, 0], degree, algebraic)
    head = regression(basis, response, degree_penalty + 1e-6)
    theta = np.concatenate([starts, head], axis=1)
    damping = np.full((len(starts), 1, 1), 0.04)
    eye = np.eye(theta.shape[1])
    for _ in range(20):
        basis, slopes = features((z @ theta[:, :p + 1])[:, :, 0], degree, algebraic)
        head = theta[:, p + 1:]
        jacobian = np.concatenate([z * (slopes @ head), basis], axis=2)
        residual = response - basis @ head
        transposed = jacobian.swapaxes(1, 2)
        step = np.linalg.solve(transposed @ jacobian + np.diag(penalty) + damping * eye,
                               transposed @ residual - penalty[None, :, None] * theta)
        step /= np.maximum(np.linalg.norm(step[:, :p + 1], axis=1, keepdims=True) / 0.7, 1)
        update = theta + step
        update[:, :p + 1] = np.clip(update[:, :p + 1], -8, 8)
        update_basis, _ = features((z @ update[:, :p + 1])[:, :, 0], degree, algebraic)
        loss = np.square(response - update_basis @ update[:, p + 1:]).sum(axis=(1, 2))
        loss += (penalty[None, :] * np.square(update[:, :, 0])).sum(axis=1)
        current = np.square(residual).sum(axis=(1, 2))
        current += (penalty[None, :] * np.square(theta[:, :, 0])).sum(axis=1)
        improving = (loss < current)[:, None, None]
        theta = np.where(improving, update, theta)
        damping = np.clip(damping * np.where(improving, 0.55, 2.5), 1e-7, 200)
    basis, _ = features((z @ theta[:, :p + 1])[:, :, 0], degree, algebraic)
    error = np.square(response - basis @ theta[:, p + 1:]).mean(axis=(1, 2))
    scale = np.linalg.norm(theta[:, :p, 0], axis=1)
    size = np.linalg.norm(theta[:, p + 2:, 0], axis=1)
    eligible = (scale < 5.5) & (size < 3.0)
    error = np.where(eligible, error, np.inf)
    return theta[:, :, 0], error


def criterion(error, complexity, count):
    return count * np.log(error + 2e-7) + np.log(count) * complexity


def compile_task(bank, x, labels, baseline=None):
    if baseline is None:
        baseline = frozen_compile(bank, x, labels)
    weights, (selection, operation) = baseline
    center = float(labels.mean())
    spread = max(float(labels.std()), 1e-8)
    target = (labels - center) / spread
    values = donor_values(bank, x)
    count = len(x)
    baseline_mse = np.square((predict(weights, x) - labels) / spread).mean()
    if baseline_mse < 1e-5:
        return baseline
    best = (criterion(baseline_mse, len(weights["head"]), count),
            tuple(selection), operation, None)
    tanh_supported = np.max(np.abs(labels)) <= 1.05
    for groups in (PAIRS, np.asarray(tuple(combinations(range(8), 3)))):
        p = groups.shape[1]
        linear, heads, errors, shortlist, z, starts = candidates(values, target, groups)
        index = int(errors.argmin())
        score = criterion(errors[index], p + 1, count)
        if score < best[0]:
            best = (score, tuple(groups[index]), "sum", heads[index])
        if p == 3 and tanh_supported:
            heads, errors = tanh_fit(linear, labels)
            index = int(errors.argmin())
            score = criterion(errors[index] / (count * spread ** 2), p + 1, count)
            if score < best[0]:
                best = (score, tuple(groups[index]), "tanh", heads[index])
        for degree in (2, 3, 4):
            for algebraic in (True, False):
                heads, errors = fit_flexible(z, starts, target, degree, algebraic)
                index = int(errors.argmin())
                score = criterion(errors[index], p + degree + 2, count) + (p == 3) * 2
                if score < best[0]:
                    family = "squash" if algebraic else "squash_tanh"
                    group = shortlist[index // (len(heads) // len(shortlist))]
                    best = (score, tuple(group), family, heads[index])
    _, selection, operation, head = best
    if head is None:
        return baseline
    head = head.copy()
    if operation in ("squash", "squash_tanh"):
        head[len(selection) + 1:] *= spread
        head[len(selection) + 1] += center
    elif operation == "sum":
        head *= spread
        head[-1] += center
    return emit(bank, selection, operation, head), (selection, operation)


def radial_fit(bank, x, labels):
    distance = np.square(x[:, None, :] - x[None, :, :]).sum(axis=2)
    center = float(labels.mean())
    target = labels - center
    best = (np.inf, None)
    for length in (0.35, 0.55, 0.8, 1.15, 1.65, 2.4):
        kernel = np.exp(-distance / (2 * length ** 2))
        for ridge in (1e-5, 1e-3, 0.02, 0.15):
            precision = np.linalg.inv(kernel + np.eye(len(x)) * ridge)
            coefficients = precision @ target
            error = np.square(coefficients[:, 0] / np.diag(precision)).mean()
            if error < best[0]:
                best = error, {"operation": np.asarray("rbf"), "support": x,
                               "head": np.r_[center, length, coefficients[:, 0]]}
    return best[1], ((), "rbf")
