"""Replay a standalone ORIGIN model on 1,024 held-out inputs."""

import json
from pathlib import Path
import sys

import numpy as np


def main():
    adaptive = Path(__file__).resolve().parent / "work" / "adaptive"
    sys.path.insert(0, str(adaptive))
    from adaptive_model import load, predict

    example = adaptive / "standalone"
    weights = load(example / "weights.npz")
    inputs = np.load(example / "inputs.npy", allow_pickle=False)
    reference = np.load(example / "predictions.npy", allow_pickle=False)
    targets = np.load(example / "targets.npy", allow_pickle=False)
    measurement = json.loads((adaptive / "summary.json").read_text(encoding="utf-8"))["standalone"]
    prediction = predict(weights, inputs)

    np.testing.assert_allclose(prediction, reference, rtol=1e-10, atol=1e-12)
    nmse = np.mean((prediction - targets) ** 2) / np.var(targets)
    np.testing.assert_allclose(nmse, measurement["nmse"], rtol=1e-8, atol=1e-12)
    if nmse > 0.01:
        raise RuntimeError("The replay exceeded the benchmark threshold.")

    match = "bit-identical" if np.array_equal(prediction, reference) else "within tolerance"
    print(f"PASS {measurement['task']} | {len(prediction):,} predictions | {match}")
    print(f"NMSE {nmse:.12f} (recorded {measurement['nmse']:.12f}, threshold 0.01)")


if __name__ == "__main__":
    main()
