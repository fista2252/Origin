"""Extend the transfer solver with affine links plus a smooth residual."""

from itertools import combinations

import numpy as np

from compiler import PAIRS, donor_values, emit
import transfer_model
import transfer_solver


def basis(index, operation):
    ones = np.ones_like(index)
    tanh = np.tanh(index)
    if operation == "affine_even":
        residual = np.logaddexp(index, -index) - np.log(2)
        derivative = tanh
    else:
        residual = tanh
        derivative = 1 - tanh ** 2
    return (np.stack([ones, index, residual], axis=-1),
            np.stack([np.zeros_like(index), ones, derivative], axis=-1))


def fit_residual(values, starts, response, operation):
    count, _, size = values.shape
    starts = starts[:, :, None, :] * np.array([0.6, 1.25])[None, None, :, None]
    starts = starts.reshape(-1, size + 1, 1)
    design = np.repeat(values, len(starts) // count, axis=0)
    design = np.concatenate([design, np.ones((*design.shape[:2], 1))], axis=2)
    features, _ = basis((design @ starts)[..., 0], operation)
    head_penalty = [1e-8, 0.00005, 0.0001]
    heads = transfer_solver.regression(features, response, head_penalty)
    theta = np.concatenate([starts, heads], axis=1)
    penalty = np.r_[np.full(size + 1, 0.00005), head_penalty]
    damping = np.full((len(starts), 1, 1), 0.025)
    eye = np.eye(theta.shape[1])
    for _ in range(24):
        features, derivatives = basis((design @ theta[:, :size + 1])[..., 0], operation)
        head = theta[:, size + 1:]
        jacobian = np.concatenate([design * (derivatives @ head), features], axis=2)
        residual = response - features @ head
        transposed = jacobian.swapaxes(1, 2)
        step = np.linalg.solve(transposed @ jacobian + np.diag(penalty) + damping * eye,
                               transposed @ residual - penalty[None, :, None] * theta)
        step /= np.maximum(np.linalg.norm(step[:, :size + 1], axis=1, keepdims=True) / 0.7, 1)
        proposed = theta + step
        proposed[:, :size + 1] = np.clip(proposed[:, :size + 1], -8, 8)
        proposed_features, _ = basis((design @ proposed[:, :size + 1])[..., 0], operation)
        new_residual = response - proposed_features @ proposed[:, size + 1:]
        loss = np.square(new_residual).sum(axis=(1, 2)) + np.square(proposed[..., 0]) @ penalty
        current = np.square(residual).sum(axis=(1, 2)) + np.square(theta[..., 0]) @ penalty
        improving = (loss < current)[:, None, None]
        theta = np.where(improving, proposed, theta)
        damping = np.clip(damping * np.where(improving, 0.55, 2.5), 1e-7, 200)
    features, _ = basis((design @ theta[:, :size + 1])[..., 0], operation)
    error = np.square(response - features @ theta[:, size + 1:]).mean(axis=(1, 2))
    eligible = (np.linalg.norm(theta[:, :size, 0], axis=1) < 5.5)
    eligible &= (np.linalg.norm(theta[:, size + 2:, 0], axis=1) < 3.0)
    return theta[..., 0], np.where(eligible, error, np.inf)


def predict(weights, x):
    operation = str(weights["operation"])
    if operation not in ("affine_even", "affine_odd"):
        return transfer_model.predict(weights, x)
    values = transfer_model.donors(weights, np.asarray(x))
    count = values.shape[1]
    head = weights["head"]
    index = values @ head[:count] + head[count]
    features, _ = basis(index, operation)
    return (features @ head[count + 1:])[:, None]


def compile_task(bank, x, labels):
    baseline = transfer_solver.compile_task(bank, x, labels)
    weights, (_, operation) = baseline
    center = float(labels.mean())
    spread = max(float(labels.std()), 1e-8)
    target = (labels - center) / spread
    values = donor_values(bank, x)
    error = np.square((predict(weights, x) - labels) / spread).mean()
    baseline_complexity = len(weights["head"]) - int(operation.startswith("squash"))
    best_score = transfer_solver.criterion(error, baseline_complexity, len(x))
    best = baseline
    for groups in (PAIRS, np.asarray(tuple(combinations(range(8), 3)))):
        size = groups.shape[1]
        _, _, _, shortlist, subset, starts = transfer_solver.candidates(values, target, groups)
        for operation in ("affine_even", "affine_odd"):
            heads, errors = fit_residual(subset, starts, target, operation)
            index = int(errors.argmin())
            score = transfer_solver.criterion(errors[index], size + 4, len(x)) + (size == 3) * 2
            if score < best_score:
                group = tuple(shortlist[index // (len(heads) // len(shortlist))])
                head = heads[index].copy()
                head[size + 1:] *= spread
                head[size + 1] += center
                best = emit(bank, group, operation, head), (group, operation)
                best_score = score
    return best
