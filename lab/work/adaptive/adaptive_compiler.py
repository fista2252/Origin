"""Infer pair and small parametric scalar link from target probes."""
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "compiler"))
from compiler import PAIRS, design_batch, donor_values, emit, fit_candidates, least_squares_batch


FREQUENCIES = np.arange(0, 5.01, 0.5)
GRID = np.array([(a, b) for a in FREQUENCIES for b in np.r_[-FREQUENCIES[:0:-1], FREQUENCIES]
                 if np.hypot(a, b) >= 0.75 and (a > 0 or b > 0)])
HARMONICS = np.arange(1, 3)
MIN_FOURIER_PROBES = 16
BIC_FIT_STOP = 0.006


def tanh_fit(design, labels):
    # The inverse link only initializes the estimate. Saturated observations
    # contribute ordinary residuals in output space, including excursions past ±1.
    clipped = np.clip(labels, -0.999, 0.999)
    weight = np.maximum(1 - np.square(clipped), 0.001)
    heads = least_squares_batch(design * weight, np.arctanh(clipped) * weight)
    penalty = np.full(design.shape[-1], 1e-5)
    for _ in range(7):
        current = np.tanh(design @ heads)
        residual = labels - current
        step = least_squares_batch(design * (1 - np.square(current)), residual, penalty)
        step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True) / 1.5, 1)
        candidate = heads + step
        loss = np.sum(np.square(labels - np.tanh(design @ candidate)), axis=1)
        old_loss = np.sum(np.square(residual), axis=1)
        heads = np.where((loss < old_loss)[:, :, None], candidate, heads)
    return heads[:, :, 0], np.sum(np.square(labels - np.tanh(design @ heads)), axis=(1, 2))


def criterion(error, count, n, variance):
    return n * np.log(error / n + max(1e-9 * variance, 1e-12)) + np.log(n) * count


def fourier_basis(donors, frequencies, order):
    angle = (donors @ frequencies[:, :, None]) * HARMONICS[:order]
    sine = np.sin(angle)
    cosine = np.cos(angle)
    basis = np.ones((*angle.shape[:2], 1 + 2 * order))
    basis[:, :, 1::2] = sine
    basis[:, :, 2::2] = cosine
    return basis, sine, cosine


def coarse_starts(donors, labels):
    angle = donors @ GRID.T
    sine, cosine = np.sin(angle), np.cos(angle)
    sine -= sine.mean(axis=1, keepdims=True)
    cosine -= cosine.mean(axis=1, keepdims=True)
    y = labels - labels.mean()
    ss = np.einsum("pns,pns->ps", sine, sine) + 1e-5
    cc = np.einsum("pns,pns->ps", cosine, cosine) + 1e-5
    sc = np.einsum("pns,pns->ps", sine, cosine)
    sy, cy = ((bank.transpose(0, 2, 1) @ y)[:, :, 0] for bank in (sine, cosine))
    gain = (cc * sy**2 - 2 * sc * sy * cy + ss * cy**2) / (ss * cc - sc**2)
    # Refine several starting directions per leading pair to cover phase aliases.
    strongest = np.argsort(-gain.max(axis=1), kind="stable")[:8]
    starts = np.argsort(-gain[strongest], axis=1, kind="stable")[:, :4]
    return np.repeat(strongest, starts.shape[1]), GRID[starts.ravel()]


def refine_fourier(donors, labels, frequencies, order):
    basis, _, _ = fourier_basis(donors, frequencies, order)
    penalty = np.full(basis.shape[-1], 1e-5)
    weights = least_squares_batch(basis, labels, penalty)
    regularizer = np.array([0, 0, 0, 1, 1, 2, 2])[:weights.shape[1] + 2]
    damping = np.full((len(donors), 1, 1), 0.02)
    for _ in range(20):
        basis, sine, cosine = fourier_basis(donors, frequencies, order)
        derivative = ((cosine * weights[:, None, 1::2, 0]
                       - sine * weights[:, None, 2::2, 0]) @ HARMONICS[:order])
        jacobian = np.concatenate((donors * derivative[:, :, None], basis), axis=2)
        residual = labels - basis @ weights
        transpose = jacobian.swapaxes(1, 2)
        diagonal = np.eye(jacobian.shape[-1]) * (damping + 0.002 * regularizer)
        step = np.linalg.solve(transpose @ jacobian + diagonal, transpose @ residual)
        step /= np.maximum(np.linalg.norm(step[:, :2], axis=1, keepdims=True) / 0.6, 1)
        updated = frequencies + step[:, :2, 0]
        updated = np.clip(updated, -6, 6)
        updated_weights = weights + step[:, 2:]
        new_basis, _, _ = fourier_basis(donors, updated, order)
        loss = np.sum(np.square(labels - new_basis @ updated_weights), axis=1)
        current = np.sum(np.square(residual), axis=1)
        improved = loss < current
        frequencies = np.where(improved, updated, frequencies)
        weights = np.where(improved[:, :, None], updated_weights, weights)
        damping = np.clip(damping * np.where(improved[:, :, None], 0.55, 3), 1e-7, 20)
    basis, _, _ = fourier_basis(donors, frequencies, order)
    error = np.sum(np.square(labels - basis @ weights), axis=(1, 2))
    identifiable = ((np.linalg.norm(frequencies, axis=1) >= 0.55)
                    & (np.linalg.norm(weights[:, 1:, 0], axis=1) <= 4 * labels.std()))
    return np.column_stack((frequencies, weights[:, :, 0])), np.where(identifiable, error, np.inf)


def compile_task(bank, x, labels):
    values = donor_values(bank, x)
    design = design_batch(values, PAIRS, False)
    variance = labels.var()
    candidates = []
    for operation in ("sum", "product", "tanh"):
        if operation == "tanh":
            heads, errors = tanh_fit(design, labels)
        else:
            heads, errors = fit_candidates(values, labels, operation, PAIRS)
        index = int(np.argmin(errors))
        candidates.append((criterion(errors[index], heads.shape[1], len(labels), variance),
                           errors[index], index, operation, heads[index]))
    best = min(candidates, key=lambda candidate: candidate[0])
    if len(labels) >= MIN_FOURIER_PROBES and best[1] > BIC_FIT_STOP * len(labels) * variance:
        donors = design[..., :2]
        pairs, starts = coarse_starts(donors, labels)
        for order in (1, 2):
            heads, errors = refine_fourier(donors[pairs], labels, starts, order)
            index = int(np.argmin(errors))
            selection = criterion(errors[index], heads.shape[1], len(labels), variance)
            if selection < best[0]:
                best = selection, errors[index], pairs[index], "fourier", heads[index]
            starts = np.where(np.isfinite(errors)[:, None], heads[:, :2], starts)
    _, _, index, operation, head = best
    pair = tuple(PAIRS[index])
    return emit(bank, pair, operation, head), (pair, operation)

