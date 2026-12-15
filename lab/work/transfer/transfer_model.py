"""Standalone NumPy runtime for a compiled transfer benchmark episode."""

import argparse

import numpy as np


def donors(weights, x):
    powers = weights["powers"].astype(np.intp, copy=False)
    degree = int(powers.max())
    normalization = np.sqrt(2 * np.arange(degree + 1) + 1)
    cut = degree + 1
    left, li = np.unique(powers[:, 0] * cut + powers[:, 1], return_inverse=True)
    right, ri = np.unique(powers[:, 2] * cut + powers[:, 3], return_inverse=True)
    features = np.polynomial.legendre.legvander(x, degree) * normalization
    a = features[:, 0, left // cut] * features[:, 1, left % cut]
    b = features[:, 2, right // cut] * features[:, 3, right % cut]
    result = np.empty((len(x), weights["donor_weights"].shape[1]))
    for column, source in enumerate(weights["donor_weights"].T):
        kernel = np.zeros((len(left), len(right)))
        kernel[li, ri] = source
        result[:, column] = np.einsum("ni,ni->n", a @ kernel, b)
    return result


def predict(weights, x):
    x = np.asarray(x)
    operation = str(weights["operation"])
    head = weights["head"]
    if operation == "rbf":
        distance = np.square(x[:, None, :] - weights["support"][None, :, :]).sum(axis=2)
        return head[0] + np.exp(-distance / (2 * head[1] ** 2)) @ head[2:, None]
    values = donors(weights, x)
    if operation == "fourier":
        angle = (values @ head[:2])[:, None] * np.arange(1, (len(head) - 1) // 2)
        result = np.sin(angle) @ head[3::2] + np.cos(angle) @ head[4::2] + head[2]
    elif operation in ("squash", "squash_tanh"):
        count = values.shape[1]
        index = values @ head[:count] + head[count]
        bounded = (index / np.sqrt(1 + index ** 2)
                   if operation == "squash" else np.tanh(index))
        result = np.polynomial.chebyshev.chebval(bounded, head[count + 1:])
    else:
        if operation == "product":
            values = np.column_stack((values.prod(axis=1), values))
        result = values @ head[:-1] + head[-1]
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
