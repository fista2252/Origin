#!/usr/bin/env python3
"""SFS-001 shared-function-substrate expressivity pilot.

Uses only the bundled public scikit-learn digits benchmark. No downloads.
"""
from __future__ import annotations
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import ndimage
import sklearn
from sklearn.datasets import load_digits


def atom_add(a, b):
    return np.asarray(a) + np.asarray(b)


def atom_sub(a, b):
    return np.asarray(a) - np.asarray(b)


def atom_mul(a, b):
    return np.asarray(a) * np.asarray(b)


def atom_sin(a):
    return np.sin(a)


def atom_cos(a):
    return np.cos(a)


def atom_affine2d(cos_theta, sin_theta, shape):
    """Inverse output-to-input map matching scipy.ndimage.rotate's sorted axes."""
    h, w = shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yin = cos_theta * (yy - cy) + sin_theta * (xx - cx) + cy
    xin = -sin_theta * (yy - cy) + cos_theta * (xx - cx) + cx
    return yin, xin


def atom_bilinear_sample(image, coords):
    """Bilinear interpolation with SciPy 'constant' boundary semantics."""
    y, x = coords
    h, w = image.shape
    out = np.zeros_like(y, dtype=np.float64)
    inside = (y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1)
    if not np.any(inside):
        return out
    yi, xi = y[inside], x[inside]
    y0, x0 = np.floor(yi).astype(np.int64), np.floor(xi).astype(np.int64)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = yi - y0, xi - x0
    out[inside] = (
        image[y0, x0] * (1 - wy) * (1 - wx)
        + image[y0, x1] * (1 - wy) * wx
        + image[y1, x0] * wy * (1 - wx)
        + image[y1, x1] * wy * wx
    )
    return out


PRIMITIVES = {
    "ADD": atom_add,
    "SUB": atom_sub,
    "MUL": atom_mul,
    "SIN": atom_sin,
    "COS": atom_cos,
    "AFFINE2D": atom_affine2d,
    "BILINEAR_SAMPLE": atom_bilinear_sample,
}
ADDITION_GRAPH = ("ADD",)
ROTATION_GRAPH = ("COS", "SIN", "AFFINE2D", "BILINEAR_SAMPLE")


def validate_graph(graph, available=None):
    available = set(PRIMITIVES if available is None else available)
    missing = sorted(set(graph) - available)
    if missing:
        raise ValueError("unavailable primitives: " + ", ".join(missing))
    return True


def execute_addition(a, b):
    validate_graph(ADDITION_GRAPH)
    return int(PRIMITIVES["ADD"](a, b))


def execute_rotation(image, angle_degrees):
    validate_graph(ROTATION_GRAPH)
    radians = np.deg2rad(angle_degrees)
    c = float(PRIMITIVES["COS"](radians))
    s = float(PRIMITIVES["SIN"](radians))
    coords = PRIMITIVES["AFFINE2D"](c, s, image.shape)
    return PRIMITIVES["BILINEAR_SAMPLE"](image, coords)


def run():
    started = time.perf_counter()
    data = load_digits()
    images = data.images.astype(np.float64) / 16.0
    labels = data.target.astype(int)

    pairs = [(a, b) for a in range(10) for b in range(10)]
    addition = [execute_addition(a, b) for a, b in pairs]
    addition_reference = [a + b for a, b in pairs]
    addition_exact = sum(a == b for a, b in zip(addition, addition_reference))

    by_angle = {}
    all_squared_errors = []
    max_abs_error = 0.0
    for angle in (15.0, 30.0, 45.0):
        squared_errors = []
        angle_max = 0.0
        for image in images:
            actual = execute_rotation(image, angle)
            reference = ndimage.rotate(
                image, angle, reshape=False, order=1,
                mode="constant", cval=0.0, prefilter=False
            )
            delta = actual - reference
            err = float(np.mean(delta * delta))
            squared_errors.append(err)
            all_squared_errors.append(err)
            angle_max = max(angle_max, float(np.max(np.abs(delta))))
        angle_rmse = float(np.sqrt(np.mean(squared_errors)))
        by_angle[str(int(angle))] = {
            "images": len(images),
            "rmse": angle_rmse,
            "max_abs_error": angle_max,
        }
        max_abs_error = max(max_abs_error, angle_max)

    rotation_rmse = float(np.sqrt(np.mean(all_squared_errors)))
    ref_range = float(images.max() - images.min())
    rotation_nrmse = rotation_rmse / ref_range

    # Ablations must fail before any scoring when required primitives are removed.
    try:
        validate_graph(ADDITION_GRAPH, set(PRIMITIVES) - {"ADD"})
        add_ablation_rejected = False
    except ValueError:
        add_ablation_rejected = True
    rotation_ablation_rejected = True
    for removed in ("AFFINE2D", "BILINEAR_SAMPLE"):
        try:
            validate_graph(ROTATION_GRAPH, set(PRIMITIVES) - {removed})
            rotation_ablation_rejected = False
        except ValueError:
            pass

    result = {
        "experiment": "SFS-001",
        "dataset": "scikit-learn load_digits (1797 labeled 8x8 images)",
        "labels_sha256": __import__("hashlib").sha256(data.target.tobytes()).hexdigest(),
        "images_sha256": __import__("hashlib").sha256(data.images.tobytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "primitive_vocabulary": list(PRIMITIVES),
        "addition": {
            "cases": len(pairs),
            "exact": addition_exact,
            "accuracy": addition_exact / len(pairs),
            "graph": list(ADDITION_GRAPH),
            "operation_nodes": len(ADDITION_GRAPH),
            "gate_pass": addition_exact == 100,
        },
        "rotation": {
            "images": len(images),
            "angles_degrees": [15, 30, 45],
            "image_angle_cases": len(images) * 3,
            "graph": list(ROTATION_GRAPH),
            "operation_nodes": len(ROTATION_GRAPH),
            "per_angle": by_angle,
            "rmse": rotation_rmse,
            "normalized_rmse": rotation_nrmse,
            "max_abs_error": max_abs_error,
            "gate_pass": rotation_rmse <= 1e-6,
        },
        "controls": {
            "addition_ablation_rejected": add_ablation_rejected,
            "rotation_affine_or_sampler_ablation_rejected": rotation_ablation_rejected,
            "same_primitive_vocabulary": True,
            "both_graphs_at_most_10_nodes": len(ADDITION_GRAPH) <= 10 and len(ROTATION_GRAPH) <= 10,
        },
        "interpretation": "Hand-authored expressivity demonstration only; not learned atom discovery, neural-network reconstruction, or strict H1.",
        "wall_seconds": time.perf_counter() - started,
    }
    result["overall_gate_pass"] = (
        result["addition"]["gate_pass"]
        and result["rotation"]["gate_pass"]
        and add_ablation_rejected
        and rotation_ablation_rejected
        and result["controls"]["both_graphs_at_most_10_nodes"]
    )
    output = Path(__file__).with_name("results.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run()
