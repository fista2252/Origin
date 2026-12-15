"""Run a compiled digit classifier with NumPy alone."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def score(model_path, pixels):
    activations = np.asarray(pixels, dtype=np.float32)
    if activations.shape == (8, 8) or activations.ndim == 1:
        activations = activations.reshape(1, -1)
    elif activations.ndim == 3 and activations.shape[1:] == (8, 8):
        activations = activations.reshape(-1, 64)
    if activations.ndim != 2 or activations.shape[1] != 64 or len(activations) == 0:
        raise ValueError("Expected one 8×8 image or an array with 64 pixels per image.")
    if not np.isfinite(activations).all() or np.any((activations < 0) | (activations > 16)):
        raise ValueError("Pixels must be finite numbers between 0 and 16.")
    activations = activations / 16.0
    with np.load(model_path, allow_pickle=False) as model:
        for index in range(len(model.files) // 2):
            activations = activations @ model[f"w{index}"] + model[f"b{index}"]
            if f"w{index + 1}" in model:
                activations = np.maximum(activations, 0)
    return activations[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="Headerless CSV or .npy input")
    args = parser.parse_args()
    try:
        pixels = (
            np.load(args.input, allow_pickle=False)
            if args.input.suffix.lower() == ".npy"
            else np.loadtxt(args.input, delimiter=",", dtype=np.float32)
        )
        margins = score(args.model, pixels)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("prediction", "margin"))
    writer.writerows((int(margin >= 0), float(margin)) for margin in margins)


if __name__ == "__main__":
    main()
