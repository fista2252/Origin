"""Run a generated ORIGIN weight file with NumPy only."""

import numpy as np


def legendre_basis(x, powers):
    degree = int(powers.max())
    basis = np.ones((len(x), len(powers)), dtype=np.float32)
    for axis in range(x.shape[1]):
        v = np.polynomial.legendre.legvander(x[:, axis], degree)
        v = v * np.sqrt(2 * np.arange(degree + 1) + 1)
        basis *= v[:, powers[:, axis]]
    return basis


def predict(file, x):
    """Load and run a standalone checkpoint without the training data or generator."""
    with np.load(file, allow_pickle=False) as saved:
        v = np.array(x, dtype=np.float32, copy=True)
        if 'powers' in saved.files:
            v = legendre_basis(v, saved['powers']) @ saved['donor_weights']
        else:
            for index in (0, 2, 4):
                v = v @ saved[f'{index}.weight'].T + saved[f'{index}.bias']
                if index in (0, 2):
                    v = v / (1. + np.exp(-v))
        i, j = np.triu_indices(v.shape[-1])
        v = np.concatenate((v, v[..., i] * v[..., j]), axis=-1)
        prediction = v @ saved['head'] + saved['intercept']
        return np.tanh(prediction) if bool(saved['link']) else prediction


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', help='Generated NPZ weight file')
    parser.add_argument('inputs', help='Input NPY array of shape (n, 4)')
    parser.add_argument('predictions', help='Destination NPY file')
    args = parser.parse_args()
    np.save(args.predictions, predict(args.weights, np.load(args.inputs, allow_pickle=False)))
