"""Shared ORIGIN pair-holdout benchmark. NumPy is the only dependency."""

from itertools import combinations

import numpy as np


EVAL_SEEDS = (101, 202, 303)
OPS = ("sum", "product", "tanh")
TEST_PAIRS = ((0, 2), (0, 5), (1, 3), (1, 6), (2, 4), (3, 7), (4, 6), (5, 7))
VALIDATION_PAIRS = ((0, 1), (1, 4), (2, 3), (2, 5), (3, 6), (4, 7))
FRESH_PAIRS = ((0, 4), (1, 7), (2, 6), (3, 5))
TRAIN_PAIRS = tuple(pair for pair in combinations(range(8), 2)
                    if pair not in TEST_PAIRS + VALIDATION_PAIRS + FRESH_PAIRS)
_SPLITS = {"train": TRAIN_PAIRS, "test": TEST_PAIRS,
           "validation": VALIDATION_PAIRS, "fresh": FRESH_PAIRS}


def _raw_primitives(x):
    a, b, c, d = np.asarray(x).T
    return np.stack((
        np.sin(2.2*a + 1.7*b - 0.8*d + 0.2),
        np.tanh(2.1*b - 1.8*c + 1.1*d - 0.2),
        np.cos(1.9*a + 1.3*c - 1.5*d + 0.4),
        np.sin(1.7*b + 1.5*c + 1.1*d - 0.5) + 0.25*a*c,
        np.tanh(1.4*a + 1.9*c + 1.7*d + 0.3) + 0.3*b*d,
        np.sin(1.6*a - 2.2*b + 1.4*c + 0.3) * np.cos(0.6*a + 0.7*d),
        np.exp(-0.65*(1.1*a - 1.6*c + 1.5*d - 0.3)**2) + 0.18*a*b,
        np.sin(1.6*b - 1.4*d) * np.tanh(1.9*a - 0.8*c + 0.5*b + 0.4),
    ), axis=1)


_REFERENCE = _raw_primitives(np.random.default_rng(17811).uniform(-1, 1, (32768, 4)))
_CENTER = _REFERENCE.mean(axis=0)
_SCALE = _REFERENCE.std(axis=0)
del _REFERENCE


def primitives(x):
    """Return eight population-standardized primitive values for each input row."""
    return (_raw_primitives(x) - _CENTER) / _SCALE


def primitive_donors():
    """Independent, scalar-output callables for constructing donor datasets."""
    return tuple(lambda x, i=i: primitives(x)[:, i:i+1] for i in range(8))


def combine(z, op, coeff):
    """Apply a target rule to two columns of primitive outputs."""
    first, second = z.T
    if op == "product":
        interaction, a, b, bias = coeff
        return (interaction*first*second + a*first + b*second + bias)[:, None]
    a, b, bias = coeff
    value = a*first + b*second + bias
    if op == "tanh":
        value = np.tanh(value)
    return value[:, None]


def tasks(split, seed):
    """Build tasks. Solvers receive x and y only. Pair, op and coeff are scoring metadata."""
    pairs = _SPLITS[split]
    rng = np.random.default_rng(np.random.SeedSequence([seed, tuple(_SPLITS).index(split)]))
    repetitions = 48 if split == "train" else 8
    result = []
    for op in OPS:
        schedule = pairs * ((repetitions + len(pairs) - 1) // len(pairs))
        schedule = [schedule[i] for i in rng.permutation(len(schedule))[:repetitions]]
        for pair in schedule:
            main = rng.uniform(0.55, 1.65, size=2) * rng.choice((-1, 1), size=2)
            bias = rng.uniform(-0.5, 0.5)
            coeff = np.r_[main, bias]
            if op == "product":
                interaction = rng.uniform(0.75, 1.7) * rng.choice((-1, 1))
                coeff = np.r_[interaction, 0.5*main, bias]
            x = rng.uniform(-1, 1, (32, 4))
            xt = rng.uniform(-1, 1, (1024, 4))
            result.append({
                "id": f"{split}-{seed}-{len(result):03}",
                "x": x, "y": combine(primitives(x)[:, pair], op, coeff),
                "xt": xt, "yt": combine(primitives(xt)[:, pair], op, coeff),
                "pair": pair, "op": op, "coeff": coeff,
            })
    return [result[i] for i in rng.permutation(len(result))]


def nmse(prediction, reference):
    """Squared prediction error relative to the evaluation population variance."""
    return float(np.mean((prediction - reference)**2) / max(np.var(reference), 1e-12))
