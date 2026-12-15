"""Generate standalone dense ReLU network weights from supervised examples."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, solve
from scipy.interpolate import CubicSpline, UnivariateSpline
from scipy.spatial.distance import pdist


_RIDGE = np.array([1e-9, 1e-6, 1e-4, 0.001, 0.01, 0.05, 0.2, 1.0, 5.0])
_SQUARE_KNOTS = np.array([-8, -6, -4.5, -3, -2, -1.25, -0.625, 0,
                          0.625, 1.25, 2, 3, 4.5, 6, 8])
_EXP_KNOTS = np.array([0, .2, .4, .65, .95, 1.3, 1.7, 2.2, 2.8, 3.6, 4.8, 6.5, 9])


def predict(weights, X):
    """Apply dense layers with ReLU on every layer except the final layer."""
    values = np.asarray(X, dtype=np.float64)
    layers = len(weights) // 2
    for layer in range(layers):
        values = values @ weights[f"W{layer}"] + weights[f"b{layer}"]
        if layer + 1 < layers:
            np.maximum(values, 0, out=values)
    return values


def _normalize(x):
    mean = x.mean(axis=0)
    centered = x - mean
    std = np.sqrt(np.mean(centered**2, axis=0))
    scale = np.maximum(std, np.max(np.abs(centered), axis=0) / 12)
    return mean, np.where(scale > 0, scale, 1.0)


def _validation_split(y, kind, rng):
    if kind == "classification":
        labels = y.argmax(axis=1)
        holdout = []
        for label in np.unique(labels):
            group = rng.permutation(np.flatnonzero(labels == label))
            if len(group) > 1:
                holdout.extend(group[:max(1, round(len(group) * 0.22))])
        valid = np.array(holdout, dtype=int)
    else:
        valid = rng.permutation(len(y))[:max(2, round(len(y) * 0.22))]
    if not len(valid):
        return np.arange(len(y)), valid
    train = np.setdiff1d(np.arange(len(y)), valid)
    return train, valid


def _score(y, values, kind, scale):
    if kind == "classification":
        mistakes = np.mean(y.argmax(axis=1) != values.argmax(axis=-1), axis=1)
        brier = np.mean(np.sum((y - values)**2, axis=-1), axis=1)
        return mistakes + 0.40 * brier
    return np.mean(((values - y) / scale)**2, axis=(1, 2))


def _feature_scale(f):
    mean = f.mean(axis=0)
    centered = f - mean
    norm = np.sqrt(np.mean(centered**2, axis=0))
    active = norm > max(np.max(norm) * 1e-6, 1e-12)
    reference = np.median(norm[active]) if active.any() else 1.0
    scale = np.maximum(norm, max(reference * 0.15, 1e-12))
    scale *= np.sqrt(f.shape[1])
    return mean, scale


def _ridge_features(f, y, q, penalties):
    fmean, fscale = _feature_scale(f)
    ymean = y.mean(axis=0)
    a = (f - fmean) / fscale
    n, p = a.shape
    if len(penalties) == 1:
        if n < p:
            gram = a @ a.T
            gram.flat[::n+1] += penalties[0] * n
            coef = a.T @ solve(gram, y - ymean, assume_a="pos")
        else:
            gram = a.T @ a
            gram.flat[::p+1] += penalties[0] * n
            coef = solve(gram, a.T @ (y - ymean), assume_a="pos")
        coef /= fscale[:, None]
        return coef, ymean - fmean @ coef
    if n < p:
        eigenvalues, vectors = eigh(a @ a.T, check_finite=False)
        left = ((q - fmean) / fscale) @ (a.T @ vectors)
        right = vectors.T @ (y - ymean)
    else:
        eigenvalues, vectors = eigh(a.T @ a, check_finite=False)
        left = ((q - fmean) / fscale) @ vectors
        right = (a @ vectors).T @ (y - ymean)
    inv = 1 / (np.maximum(eigenvalues, 0)[None, :] + penalties[:, None] * n)
    return np.einsum("ij,tj,jk->tik", left, inv, right, optimize=True) + ymean


def _unit_columns(directions):
    norm = np.linalg.norm(directions, axis=0)
    return directions[:, norm > 1e-10] / norm[norm > 1e-10]


def _hinges(x, y, seed, wide):
    n, d = x.shape
    rng = np.random.default_rng(seed)
    xy = x.T @ (y - y.mean(axis=0))
    supervised = _unit_columns(xy)
    covariance = x.T @ x / n
    _, principal = eigh(covariance, subset_by_index=(max(0, d - 12), d - 1))
    if supervised.shape[1]:
        rotated = supervised - principal @ (principal.T @ supervised)
        supervised = _unit_columns(np.column_stack((supervised, rotated)))
    variance = np.var(x, axis=0)
    individual = np.argsort(variance, kind="stable")[::-1][:min(128, d)]
    random = _unit_columns(rng.normal(size=(d, min(224 if wide else 80, max(12, 12*d)))))
    pairs = rng.choice(d, size=(2, min(60, max(8, 6*d))), replace=True)
    interactions = np.eye(d)[:, pairs[0]] + rng.choice((-1, 1), pairs.shape[1]) * np.eye(d)[:, pairs[1]]
    learned = np.column_stack((supervised, principal))
    directions = [
        (np.eye(d)[:, individual], (.18, .42, .62, .82) if wide else (.25, .5, .75)),
        (learned, (.08, .22, .40, .60, .78, .92)),
        (random, (.12, .34, .66, .88) if wide else (.25, .75)),
        (_unit_columns(interactions), (.25, .5, .75) if wide else (.5,)),
    ]
    weights = [np.eye(d), -np.eye(d)]
    bias = [np.zeros(d), np.zeros(d)]
    for bank, quantiles in directions:
        if bank.shape[1]:
            thresholds = np.quantile(x @ bank, quantiles, axis=0)
            weights.append(np.tile(bank, len(quantiles)))
            bias.append(-thresholds.ravel())
    return np.column_stack(weights), np.concatenate(bias)


def _square_sum(x):
    return np.interp(x, _SQUARE_KNOTS, _SQUARE_KNOTS**2).sum(axis=1)


def _exp_features(x, centers, gamma):
    # Within the outer square knots this is the same graph exported below.
    sq = _square_sum(x)
    edge = _SQUARE_KNOTS[-1]
    slope = edge + _SQUARE_KNOTS[-2]
    sq += slope * np.maximum(np.abs(x) - edge, 0).sum(axis=1)
    distances = sq[:, None] + np.sum(centers**2, axis=1) - 2 * x @ centers.T
    return np.interp(gamma * distances, _EXP_KNOTS, np.exp(-_EXP_KNOTS),
                     left=1.0, right=np.exp(-_EXP_KNOTS[-1]))


def _kernel(x, seed, bandwidth):
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(x), min(320, len(x)), replace=False)
    centers = x[selected]
    distances = pdist(centers, metric="sqeuclidean")
    nonzero = distances[distances > 1e-12]
    typical = np.median(nonzero) if nonzero.size else 1.0
    return centers, bandwidth / typical


def _kernel_weights(d, centers, gamma, coef, bias):
    left_slope = _SQUARE_KNOTS[0] + _SQUARE_KNOTS[1]
    slopes = np.diff(_SQUARE_KNOTS**2) / np.diff(_SQUARE_KNOTS)
    # Carry both signs of x with the shared piecewise-linear sum of squares.
    eye = np.eye(d)
    w0 = np.column_stack((eye, -eye, np.tile(eye, len(_SQUARE_KNOTS) - 2)))
    b0 = np.r_[np.zeros(2*d), np.repeat(-_SQUARE_KNOTS[1:-1], d)]
    w1 = np.zeros((len(b0), 2*d+1))
    w1[:2*d, :2*d] = np.eye(2*d)
    w1[:d, -1] = left_slope
    w1[d:2*d, -1] = -left_slope
    w1[2*d:, -1] = np.repeat(np.diff(slopes), d)
    b1 = np.r_[np.zeros(2*d), d*(_SQUARE_KNOTS[0]**2 - left_slope*_SQUARE_KNOTS[0])]
    values = np.exp(-_EXP_KNOTS)
    slopes = np.diff(values) / np.diff(_EXP_KNOTS)
    changes = np.diff(np.r_[0.0, slopes, 0.0])
    projection = gamma * np.vstack((-2*centers.T, 2*centers.T, np.ones(len(centers))))
    w2 = np.tile(projection, len(_EXP_KNOTS))
    b2 = (gamma*np.sum(centers**2, axis=1)[None, :] - _EXP_KNOTS[:, None]).ravel()
    w3 = (changes[:, None, None] * coef[None, :, :]).reshape(-1, coef.shape[1])
    return {"W0": w0, "b0": b0, "W1": w1, "b1": b1, "W2": w2, "b2": b2,
            "W3": w3, "b3": bias + values[0]*coef.sum(axis=0)}


def _spline(x, y, smoothing):
    xs, index, count = np.unique(x[:, 0], return_inverse=True, return_counts=True)
    if len(xs) < 3:
        return None
    ys = np.zeros((len(xs), y.shape[1]))
    np.add.at(ys, index, y)
    ys /= count[:, None]
    if smoothing == 0:
        return CubicSpline(xs, ys, bc_type="natural")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        splines = [UnivariateSpline(xs, column, w=np.sqrt(count), k=min(3, len(xs)-1),
                                    s=smoothing * len(x) * max(np.var(column), 1e-24))
                   for column in ys.T]
    return lambda q: np.column_stack([spl(q) for spl in splines])


def _spline_values(spline, low, high, x):
    # Linear tails extend the model outside the observed interval.
    edge = max((high-low)*1e-4, 1e-10)
    y = spline(np.clip(x, low, high))
    lo = (spline([low + edge])[0] - spline([low])[0]) / edge
    hi = (spline([high])[0] - spline([high - edge])[0]) / edge
    return y + np.minimum(x - low, 0)[:, None]*lo + np.maximum(x - high, 0)[:, None]*hi


def _spline_weights(spline, x):
    knots = np.unique(x[:, 0])
    if len(knots) <= 192:
        alpha = np.arange(8) / 8
        grid = np.r_[(knots[:-1, None] + np.diff(knots)[:, None]*alpha).ravel(), knots[-1]]
    else:
        grid = np.linspace(knots[0], knots[-1], 1537)
    values = spline(grid)
    slopes = np.diff(values, axis=0) / np.diff(grid)[:, None]
    return {"W0": np.r_[1.0, -1.0, np.ones(len(grid)-2)][None, :],
            "b0": np.r_[0.0, 0.0, -grid[1:-1]],
            "W1": np.vstack((slopes[0], -slopes[0], np.diff(slopes, axis=0))),
            "b1": values[0] - grid[0]*slopes[0]}


def fit(X, Y, kind="regression", seed=42):
    """Generate a ReLU MLP by support validation and closed-form coefficient solves."""
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y):
        raise ValueError("X and Y must be 2D with the same row count")
    n, d = X.shape
    k = Y.shape[1]
    if not (8 <= n <= 1500 and 1 <= d <= 256 and 1 <= k <= 20):
        raise ValueError("Expected 8–1500 examples, 1–256 inputs and 1–20 outputs")
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("X and Y must be finite")
    if kind not in ("regression", "classification"):
        raise ValueError("kind must be regression or classification")
    if kind == "classification" and not (np.isin(Y, (0, 1)).all() and (Y.sum(1) == 1).all()):
        raise ValueError("classification Y must contain one-hot labels")
    if not isinstance(seed, (np.integer, int)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    train, valid = _validation_split(Y, kind, np.random.default_rng(seed))
    mean, scale = _normalize(X[train])
    x = (X[train] - mean) / scale
    q = (X[valid] - mean) / scale
    y = Y[train]
    sy = np.maximum(Y.std(axis=0), 1e-12)
    best = float("inf")
    chosen = ("linear", None, 0.01)

    def choose(name, option, penalties, values):
        nonlocal best, chosen
        scores = _score(Y[valid], values, kind, sy)
        finite = np.where(np.isfinite(scores), scores, np.inf)
        index = np.argmin(finite)
        if finite[index] < best:
            best = float(finite[index])
            chosen = (name, option, float(penalties[index]))

    if len(valid) and np.ptp(y, axis=0).max() != 0:
        choose("linear", None, _RIDGE, _ridge_features(x, y, q, _RIDGE))
        for wide in (False, True):
            w, b = _hinges(x, y, seed, wide)
            features = np.maximum(x @ w + b, 0)
            query = np.maximum(q @ w + b, 0)
            choose("relu", wide, _RIDGE, _ridge_features(features, y, query, _RIDGE))
        for bandwidth in (0.2, 1.0, 4.0):
            centers, gamma = _kernel(x, seed, bandwidth)
            features = _exp_features(x, centers, gamma)
            query = _exp_features(q, centers, gamma)
            choose("radial", bandwidth, _RIDGE, _ridge_features(features, y, query, _RIDGE))
        if d == 1 and kind == "regression":
            for smoothing in (0, 0.0001, 0.001, 0.01, 0.04, 0.15):
                spline = _spline(x, y, smoothing)
                if spline is not None:
                    values = _spline_values(spline, x.min(), x.max(), q[:, 0])
                    choose("spline", None, [smoothing], values[None, :, :])

    family, option, penalty = chosen
    mean, scale = _normalize(X)
    x = (X - mean) / scale
    if family == "linear":
        w, b = _ridge_features(x, Y, x, [penalty])
        weights = {"W0": w, "b0": b}
    elif family == "relu":
        w, b = _hinges(x, Y, seed, option)
        coef, bias = _ridge_features(np.maximum(x @ w + b, 0), Y, x, [penalty])
        weights = {"W0": w, "b0": b, "W1": coef, "b1": bias}
    elif family == "radial":
        centers, gamma = _kernel(x, seed, option)
        coef, bias = _ridge_features(_exp_features(x, centers, gamma), Y, x, [penalty])
        weights = _kernel_weights(d, centers, gamma, coef, bias)
    else:
        weights = _spline_weights(_spline(x, Y, penalty), x)
    weights["W0"] = weights["W0"] / scale[:, None]
    weights["b0"] = weights["b0"] - mean @ weights["W0"]
    return weights, {
        "family": family,
        "option": option,
        "regularization": penalty,
        "validation_score": best if np.isfinite(best) else None,
        "validation_examples": len(valid),
        "layers": len(weights) // 2,
        "parameters": sum(array.size for array in weights.values()),
        "optimizer_steps": 0,
    }
