"""Standalone ORIGIN weight-file inference. Requires only NumPy."""

import numpy as np


def legendre_basis(x, powers):
    max_degree = int(powers.max())
    columns = []
    for axis in range(x.shape[1]):
        legendre = np.polynomial.legendre.legvander(x[:, axis], max_degree)
        columns.append(legendre * np.sqrt(2*np.arange(max_degree + 1) + 1))
    basis = np.ones((len(powers), len(x))).T
    for axis, values in enumerate(columns):
        basis *= values[:, powers[:, axis]]
    return basis


def evaluate_donors(x, powers, weights):
    # Factor the four-coordinate tensor into two two-coordinate bases. Dense
    # matrix multiplication replaces materializing every four-way product.
    powers = powers.astype(np.intp, copy=False)
    extent = int(powers.max()) + 1
    left, left_index = np.unique(powers[:, 0]*extent + powers[:, 1], return_inverse=True)
    right, right_index = np.unique(powers[:, 2]*extent + powers[:, 3], return_inverse=True)
    left_basis = legendre_basis(x[:, :2], np.column_stack((left // extent, left % extent)))
    right_basis = legendre_basis(x[:, 2:], np.column_stack((right // extent, right % extent)))
    output = np.empty((len(x), weights.shape[1]))
    for donor in range(weights.shape[1]):
        kernel = np.zeros((len(left), len(right)))
        kernel[left_index, right_index] = weights[:, donor]
        output[:, donor] = np.einsum("ni,ni->n", left_basis @ kernel, right_basis)
    return output


def infer_program(z, operation, weights):
    if operation == "product":
        z = np.column_stack((z[:, 0]*z[:, 1], z))
    output = z @ weights[:-1] + weights[-1]
    if operation == "tanh":
        output = np.tanh(output)
    return output[:, None]


def predict(model, x):
    """Evaluate x with an in-memory checkpoint dict or np.load result."""
    values = evaluate_donors(np.asarray(x), model["powers"], model["donor_weights"])
    return infer_program(values, str(model["operation"]), model["head"])


def load(path):
    """Read a standalone array checkpoint with pickle disabled."""
    with np.load(path, allow_pickle=False) as weights:
        return {name: weights[name] for name in weights.files}


def save(path, model):
    np.savez_compressed(path, **model)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="NPZ checkpoint")
    parser.add_argument("inputs", help="NumPy NPY array of shape (n, 4)")
    parser.add_argument("predictions", help="Path for output NPY array")
    args = parser.parse_args()
    np.save(args.predictions, predict(load(args.weights), np.load(args.inputs, allow_pickle=False)))
