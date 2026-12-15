"""Run adaptive ORIGIN artifacts with NumPy and a learned weight file."""
import argparse

import numpy as np


def legendre_basis(x, powers):
    degree = int(powers.max())
    basis = np.ones((len(x), len(powers)))
    normalization = np.sqrt(2 * np.arange(degree + 1) + 1)
    for axis in range(x.shape[1]):
        values = np.polynomial.legendre.legvander(x[:, axis], degree) * normalization
        basis *= values[:, powers[:, axis]]
    return basis


def evaluate_donors(x, powers, weights):
    powers = powers.astype(np.intp, copy=False)
    extent = int(powers.max()) + 1
    left, left_index = np.unique(powers[:, 0] * extent + powers[:, 1], return_inverse=True)
    right, right_index = np.unique(powers[:, 2] * extent + powers[:, 3], return_inverse=True)
    left_basis = legendre_basis(x[:, :2], np.column_stack((left // extent, left % extent)))
    right_basis = legendre_basis(x[:, 2:], np.column_stack((right // extent, right % extent)))
    output = np.empty((len(x), weights.shape[1]))
    for index, donor in enumerate(weights.T):
        kernel = np.zeros((len(left), len(right)))
        kernel[left_index, right_index] = donor
        output[:, index] = np.einsum("ni,ni->n", left_basis @ kernel, right_basis)
    return output


def predict(weights, x):
    donors = evaluate_donors(np.asarray(x), weights["powers"], weights["donor_weights"])
    operation = str(weights["operation"])
    head = weights["head"]
    if operation == "fourier":
        angle = (donors @ head[:2])[:, None] * np.arange(1, (len(head) - 1) // 2)
        result = np.sin(angle) @ head[3::2] + np.cos(angle) @ head[4::2] + head[2]
    else:
        if operation == "product":
            donors = np.column_stack((donors.prod(axis=1), donors))
        result = donors @ head[:-1] + head[-1]
        if operation == "tanh":
            result = np.tanh(result)
    return result[:, None]


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("inputs")
    parser.add_argument("predictions")
    args = parser.parse_args()
    np.save(args.predictions, predict(load(args.weights), np.load(args.inputs, allow_pickle=False)))
