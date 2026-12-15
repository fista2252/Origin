"""Compile a two-donor model from input-output probes (x, y)."""

from itertools import combinations, product

import numpy as np

from model import infer_program, legendre_basis


PAIRS = np.asarray(tuple(combinations(range(8), 2)))


def powers_upto(degree):
    return np.asarray([p for p in product(range(degree + 1), repeat=4) if sum(p) <= degree],
                      dtype=np.int8)


def fit_donors(observe, degree=10, threshold=0.0002):
    """Fit each donor's Legendre readout to its sampled scalar outputs."""
    nodes, weights = np.polynomial.legendre.leggauss(degree + 2)
    x = np.asarray(list(product(nodes, repeat=4)))
    sample = observe(x).reshape((len(nodes),)*4 + (8,))
    transform = np.polynomial.legendre.legvander(nodes, degree).T
    transform *= np.sqrt(2*np.arange(degree + 1) + 1)[:, None] * (weights/2)
    coeff = np.einsum("ia,jb,kc,ld,abcdh->ijklh", transform, transform, transform,
                      transform, sample, optimize=True)
    powers = powers_upto(degree)
    coeff = coeff[tuple(powers.T)]
    coeff[np.abs(coeff) < threshold] = 0
    keep = np.any(coeff != 0, axis=1)
    return {"powers": powers[keep], "donor_weights": coeff[keep]}


def donor_values(bank, x):
    return legendre_basis(x, bank["powers"]) @ bank["donor_weights"]


def design_batch(values, pairs, interaction):
    z = values[:, pairs].transpose(1, 0, 2)
    columns = [z, np.ones((*z.shape[:2], 1))]
    if interaction:
        columns.insert(0, np.prod(z, axis=2, keepdims=True))
    return np.concatenate(columns, axis=2)


def least_squares_batch(designs, y, penalty=None):
    transposed = designs.swapaxes(1, 2)
    if penalty is None:
        penalty = np.repeat(1e-9, designs.shape[-1])
    lhs = transposed @ designs + np.diag(penalty)
    rhs = transposed @ y
    return np.linalg.solve(lhs, rhs)


def fit_candidates(values, y, op, pairs):
    design = design_batch(values, pairs, op == "product")
    if op == "tanh":
        y_link = np.arctanh(np.clip(y, -0.999999, 0.999999))
        scale = 1 - np.square(y)
        heads = least_squares_batch(design * scale, y_link * scale)
        for _ in range(2):
            prediction = np.tanh(design @ heads)
            derivative = 1 - np.square(prediction)
            updated = heads + least_squares_batch(design * derivative, y - prediction,
                                                  np.repeat(1e-5, design.shape[-1]))
            improved = np.sum((np.tanh(design @ updated) - y)**2, axis=1) < np.sum(
                (prediction - y)**2, axis=1)
            heads = np.where(improved[:, :, None], updated, heads)
        prediction = np.tanh(design @ heads)
    else:
        heads = least_squares_batch(design, y)
        prediction = design @ heads
    error = ((prediction - y)**2).sum(axis=(1, 2))
    return heads[:, :, 0], error


def find_program(values, y, pairs=PAIRS, ops=("sum", "product", "tanh"), penalty=2.0):
    """Marginalize continuous head weights by least squares and select a discrete program."""
    best = None
    for op in ops:
        if op == "tanh" and np.max(np.abs(y)) >= 1:
            continue
        heads, error = fit_candidates(values, y, op, pairs)
        idx = int(np.argmin(error))
        # Gaussian information criterion with a relative floor for approximation noise.
        floor = max(np.var(y)*1e-9, 1e-12)
        score = len(y)*np.log(error[idx]/len(y) + floor) + penalty*len(heads[idx])
        if best is None or score < best[0]:
            best = score, tuple(pairs[idx]), op, heads[idx]
    return best[1:]


def emit(bank, pair, operation, head):
    donor_weights = bank["donor_weights"][:, pair]
    keep = np.any(donor_weights != 0, axis=1)
    return {"powers": bank["powers"][keep], "donor_weights": donor_weights[keep],
            "operation": np.asarray(operation), "head": head}


def compile_task(bank, x, y):
    """Infer the latent rule and emit only the weights needed to run the task."""
    pair, op, head = find_program(donor_values(bank, x), y)
    return emit(bank, pair, op, head), (pair, op)
