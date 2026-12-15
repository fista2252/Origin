"""Deterministic smoke tests and export checks for the generator."""

from io import BytesIO
import json
import time

import numpy as np

from engine import _exp_features, _kernel_weights, fit, predict


def assert_detached(weights, query, expected):
    blob = BytesIO()
    np.savez_compressed(blob, **weights)
    blob.seek(0)
    with np.load(blob, allow_pickle=False) as archive:
        computed = np.asarray(query, dtype=np.float64)
        for layer in range(len(archive.files) // 2):
            computed = computed @ archive[f"W{layer}"] + archive[f"b{layer}"]
            if f"W{layer + 1}" in archive.files:
                computed = np.maximum(computed, 0)
    np.testing.assert_array_equal(computed, expected)


def check_case(name, x, y, n, minimum, kind="regression"):
    start = time.perf_counter()
    weights, info = fit(x[:n], y[:n], kind=kind)
    predictions = predict(weights, x[n:])
    assert predictions.shape == y[n:].shape
    assert info["optimizer_steps"] == 0
    assert all(np.all(np.isfinite(values)) for values in weights.values())
    json.dumps(info, allow_nan=False)
    assert_detached(weights, x[n:], predictions)
    if kind == "classification":
        metric = np.mean(predictions.argmax(1) == y[n:].argmax(1))
        assert metric >= minimum, (name, metric)
        label = "accuracy"
    else:
        metric = np.mean((predictions - y[n:]) ** 2) / np.mean(np.var(y[n:], axis=0))
        assert metric <= minimum, (name, metric)
        label = "NMSE"
    print(f"{name}: {label}={metric:.8g}, family={info['family']}, "
          f"parameters={info['parameters']}, fit and checks={time.perf_counter() - start:.3f}s")


def main():
    rng = np.random.default_rng(101)
    x = rng.uniform(-2, 2, (164, 6))
    check_case("affine", x, x @ rng.normal(size=(6, 3)) + 3, 64, 1e-8)

    x = rng.uniform(-2, 2, (150, 1))
    check_case("univariate wave", x, np.sin(5*x) + 0.2*x, 50, 0.002)

    rng = np.random.default_rng(101)
    x = rng.uniform(-2, 2, (228, 2))
    y = np.eye(2)[(x[:, 0] * x[:, 1] > 0).astype(int)]
    check_case("quadrant classification", x, y, 128, 0.88, "classification")
    first, first_info = fit(x[:128], y[:128], "classification", seed=72)
    second, second_info = fit(x[:128], y[:128], "classification", seed=72)
    assert first_info == second_info
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])

    x = rng.normal(size=(8, 256))
    y = np.tile(np.arange(20.0), (8, 1))
    weights, info = fit(x, y)
    np.testing.assert_allclose(predict(weights, x), y, atol=1e-12)
    assert info["optimizer_steps"] == 0

    rng = np.random.default_rng(101)
    samples = rng.normal(size=(32, 6)) * 5
    centers = rng.normal(size=(8, 6)) * 3
    coef = rng.normal(size=(8, 2))
    bias = rng.normal(size=2)
    native = predict(_kernel_weights(6, centers, .03, coef, bias), samples)
    np.testing.assert_allclose(native, _exp_features(samples, centers, .03) @ coef + bias,
                               atol=1e-12, rtol=1e-12)

    rng = np.random.default_rng(223)
    x = rng.normal(size=(1532, 256))
    check_case("maximum support and dimensions", x, x @ rng.normal(size=(256, 20)), 1500, 1e-7)

    try:
        fit(np.full((8, 2), np.nan), np.zeros((8, 1)))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN input was accepted")
    print("All generator checks passed.")


if __name__ == "__main__":
    main()
