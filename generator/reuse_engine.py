"""Compile image statistics into a NumPy feature map and a ridge head."""

import numpy as np


PATCH_SIZE = 4
FILTER_COUNT = 24


def _patches(x):
    images = np.asarray(x, dtype=np.float64).reshape(-1, 8, 8) / 16.0
    windows = np.lib.stride_tricks.sliding_window_view(images, (PATCH_SIZE, PATCH_SIZE), axis=(1, 2))
    return windows.reshape(len(images), 5, 5, PATCH_SIZE**2)


def _pooling():
    masks = []
    for rows, cols in ((slice(None), slice(None)), (slice(0, 3), slice(0, 3)),
                       (slice(0, 3), slice(2, 5)), (slice(2, 5), slice(0, 3)),
                       (slice(2, 5), slice(2, 5))):
        mask = np.zeros((5, 5))
        mask[rows, cols] = 1.0
        masks.append(mask.ravel() / np.sqrt(mask.sum()))
    return np.asarray(masks)


def _normalize_rows(z, floor=1e-12):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), floor)


def _learn_filters(x, seed):
    """Unlabeled spherical clustering of contrast-normalized source patches."""
    samples = _patches(x).reshape(-1, PATCH_SIZE**2)
    samples -= samples.mean(axis=1, keepdims=True)
    samples = _normalize_rows(samples[np.linalg.norm(samples, axis=1) >= 0.3])
    rng = np.random.default_rng(seed)
    centers = samples[rng.choice(len(samples), FILTER_COUNT, replace=False)]
    for _ in range(12):
        labels = (samples @ centers.T).argmax(axis=1)
        groups = np.zeros_like(centers)
        np.add.at(groups, labels, samples)
        active = np.linalg.norm(groups, axis=1) > 0
        centers[active] = _normalize_rows(groups[active])
    return centers.T


def _fourier_filters():
    coordinate = (np.arange(PATCH_SIZE) + 0.5) / PATCH_SIZE
    harmonic = np.cos(np.pi * np.arange(PATCH_SIZE)[:, None] * coordinate)
    pairs = sorted(((i, j) for i in range(PATCH_SIZE) for j in range(PATCH_SIZE) if i or j),
                   key=lambda pair: (sum(pair), pair))
    basis = [_normalize_rows(np.outer(harmonic[i], harmonic[j]).ravel()) for i, j in pairs]
    return np.asarray(basis + [-item for item in basis[:FILTER_COUNT - len(basis)]]).T


def _patch_features(w, x):
    patches = _patches(x)
    mean = patches.mean(axis=-1, keepdims=True)
    centered = _normalize_rows(patches - mean, 0.5)
    response = np.maximum(centered @ w["filters"] - 0.15, 0)
    response = np.concatenate((response, mean), axis=-1).reshape(len(x), 25, -1)
    return (w["pool"] @ response).reshape(len(x), -1)


def _whitener(x, residual, shrinkage):
    scale = np.sqrt(np.mean(residual**2))
    residual = residual / max(scale, 1e-12)
    spectrum, directions = np.linalg.eigh(residual.T @ residual / len(x))
    # Partial whitening retains broad between-class directions while tempering noise.
    return (directions * (np.maximum(spectrum, 0) + shrinkage)**-0.34) @ directions.T


def prepare(x, source_y, mode, seed=1931):
    """Prepare reusable parameters from source rows or an input-shape prior."""
    if mode in ("patch", "random", "fourier"):
        if mode == "patch":
            filters = _learn_filters(x, seed)
        elif mode == "fourier":
            filters = _fourier_filters()
        else:
            filters = np.random.default_rng(seed).standard_normal((FILTER_COUNT, PATCH_SIZE**2))
            filters = _normalize_rows(filters - filters.mean(axis=1, keepdims=True)).T
        return {"filters": filters, "pool": _pooling()}
    if mode == "source_metric":
        z = np.asarray(x, dtype=np.float64) / 16.0
        centers = (source_y.T @ z) / source_y.sum(axis=0)[:, None]
        within_class = z - source_y @ centers
        return {"projection": _whitener(z, within_class, 0.12)}
    if mode == "identity":
        return {}
    raise ValueError(f"Unknown transfer representation {mode!r}")


def features(weights, x):
    raw = np.asarray(x, dtype=np.float64) / 16.0
    if "scale" in weights:
        return raw / weights["scale"]
    if "filters" in weights:
        pooled = _patch_features(weights, x)
        basic = np.hstack((0.40 * raw, 1.25 * pooled))
        if "donor_w" in weights:
            hidden = _shifted_relu(weights, x)
            return np.hstack((basic, hidden * weights["donor_scale"]))
        return basic
    if "projection" in weights:
        return raw @ weights["projection"]
    return raw


def _shifted_relu(w, x):
    images = np.asarray(x, dtype=np.float64).reshape(-1, 8, 8)
    padded = np.pad(images, ((0, 0), (0, 0), (1, 1)))
    views = [
        padded[:, :, i:i + 8].reshape(-1, 64) for i in range(3)
    ]
    values = [np.maximum(view @ w["donor_w"] + w["donor_b"], 0.0) for view in views]
    return (values[0] + 2.0 * values[1] + values[2]) / 4.0


def prepare_shifted_donor(fourier, donor, source_x):
    """Scale a horizontally pooled donor embedding against the Fourier embedding."""
    functions = {"donor_w": donor["W0"], "donor_b": donor["b0"]}
    h = _shifted_relu(functions, source_x)
    basic_scale = np.sqrt(features(fourier, source_x).var(axis=0).sum())
    hidden_scale = np.sqrt(h.var(axis=0).sum())
    return {**fourier, **functions, "donor_scale": np.array(basic_scale / max(hidden_scale, 1e-12))}


def _head(f, y, use_rbf):
    """Tune a linear or RBF ridge penalty by exact support-only LOO."""
    mean, intercept = f.mean(axis=0), y.mean(axis=0)
    if use_rbf:
        norm = np.sum(f**2, axis=1)
        distance = np.maximum(norm[:, None] + norm - 2 * (f @ f.T), 0.0)
        median = np.median(distance[distance > 1e-12])
        kernels = ((factor / median, np.exp(-factor * distance / median))
                   for factor in (0.1, 0.5, 2.0, 8.0))
    else:
        centered = f - mean
        kernels = ((0.0, centered @ centered.T),)

    candidates = []
    for gamma, kernel in kernels:
        kmean = kernel.mean(axis=0)
        gram = kernel - kmean[:, None] - kmean + kmean.mean()
        spectrum, vectors = np.linalg.eigh(gram)
        spectrum = np.maximum(spectrum, 0.0)
        coeff = vectors.T @ (y - intercept)
        base = max(spectrum.mean(), 1e-12)
        for factor in (1e-4, 0.003, 0.03, 0.3, 3.0):
            penalty = factor * base
            smoother = spectrum / (spectrum + penalty)
            fitted = (vectors * smoother) @ coeff + intercept
            leverage = vectors**2 @ smoother + 1 / len(y)
            error = (y - fitted) / np.maximum((1 - leverage)[:, None], 1e-9)
            miss = np.mean((y - error).argmax(axis=1) != y.argmax(axis=1))
            loss = miss + 0.02 * np.mean(np.sum(error**2, axis=1))
            dual = vectors @ (coeff / (spectrum + penalty)[:, None])
            candidates.append((loss, gamma, penalty, dual, kmean))
    loss, gamma, penalty, dual, kmean = min(candidates, key=lambda row: row[0])
    if use_rbf:
        w = {"centers": f, "gamma": np.array(gamma), "head": dual, "offset": intercept - kmean @ dual}
    else:
        head = (f - mean).T @ dual
        w = {"head": head, "offset": intercept - mean @ head}
    return w, {"loo_loss": float(loss), "gamma": float(gamma), "penalty": float(penalty)}


def fit(representation, x, y, use_rbf=False):
    """Generate a classifier using only the prepared arrays and target support."""
    head, detail = _head(features(representation, x), y, use_rbf)
    return {**representation, **head}, detail


def predict(weights, x):
    """Standalone runtime. Inputs are unnormalized 64-pixel rows."""
    z = features(weights, x)
    if "centers" in weights:
        centers = weights["centers"]
        distance = (np.sum(z**2, axis=1)[:, None] + np.sum(centers**2, axis=1)
                    - 2.0 * (z @ centers.T))
        z = np.exp(-weights["gamma"] * np.maximum(distance, 0.0))
    return z @ weights["head"] + weights["offset"]
