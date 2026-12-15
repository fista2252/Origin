"""Fit three simulated motion donors, compose six video models, and score their rollouts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import warnings

import numpy as np
import torch

from video import CENTER_SCALE, FRAME_COUNT, FRAME_SIZE, LATENT_SIZE, VideoGenerator, initial_state, motion_features


APPEARANCES = ("digit2_styleA", "digit8_styleB", "digit3_styleE", "digit5_styleD", "digit9_styleC", "digit4_styleA")
FAMILIES = ("orbit", "swing", "spiral")
TRAJECTORIES_PER_CELL = 42
TEST_COUNT = 24
SEED = 411605
FORCES = {
    "orbit": (np.array([[0.014, -0.004], [0.004, 0.014]]),
              np.array([[0.976, -0.050], [0.050, 0.976]]), 0.006),
    "swing": (np.array([[0.021, 0.008], [0.008, 0.008]]),
              np.array([[0.982, 0.012], [-0.012, 0.982]]), 0.012),
    "spiral": (np.array([[0.014, 0.004], [0.004, 0.021]]),
               np.array([[0.936, 0.046], [-0.046, 0.936]]), 0.015),
}


def simulate(controls, family):
    """Return labeled center observations from a synthetic discrete force model."""
    spring, velocity_map, stiffness = FORCES[family]
    position, velocity = [value.numpy() for value in initial_state(torch.from_numpy(controls))]
    path = [position, position + velocity]
    for _ in range(FRAME_COUNT - 2):
        position = path[-1]
        velocity = (velocity @ velocity_map.T - position @ spring.T
                    - stiffness * position * (position ** 2).sum(axis=1, keepdims=True)
                    - 0.09 * velocity * np.linalg.norm(velocity, axis=1, keepdims=True))
        path.append(position + velocity)
    return torch.from_numpy(np.stack(path, axis=1))


def regression_rows(path):
    position = path[:, 1:-1].reshape(-1, 2)
    delta = path[:, 1:] - path[:, :-1]
    return motion_features(position, delta[:, :-1].reshape(-1, 2)), delta[:, 1:].reshape(-1, 2)


def fit(source):
    features, targets = regression_rows(torch.cat(source, dim=0))
    regularization = torch.eye(features.shape[1], dtype=features.dtype) * 1e-6
    return torch.linalg.solve(features.T @ features + regularization, features.T @ targets).float()


def errors(prediction, video, target, reference, background):
    center_error = (prediction - target) * (FRAME_SIZE / 2 * CENTER_SCALE)
    pixel_error = (video - reference).square().mean(dim=-1)
    foreground = ((reference - background).abs().amax(dim=-1) > 0.04
                  ) | ((video - background).abs().amax(dim=-1) > 0.04)
    return {
        "center_rmse_px": center_error.square().sum(dim=-1).mean().sqrt().item(),
        "final_center_rmse_px": center_error[:, -1].square().sum(dim=-1).mean().sqrt().item(),
        "pixel_rmse": pixel_error.mean().sqrt().item(),
        "foreground_union_pixel_rmse": pixel_error[foreground].mean().sqrt().item(),
    }


def measure_ms(operation, iterations=8):
    operation()
    samples = []
    for _ in range(iterations):
        start = perf_counter()
        operation()
        samples.append(1000 * (perf_counter() - start))
    return median(samples)


@torch.inference_mode()
def experiment(donors, output, seed):
    output.mkdir(parents=True, exist_ok=True)
    weight_dir = output / "weights"
    weight_dir.mkdir(exist_ok=True)
    source_rng = np.random.default_rng(seed)
    test_rng = torch.Generator().manual_seed(seed + 10000)
    preview_rng = torch.Generator().manual_seed(seed + 20000)
    source = {family: [] for family in FAMILIES}
    admitted, withheld = [], []
    for index, appearance in enumerate(APPEARANCES):
        for column, family in enumerate(FAMILIES):
            if index % len(FAMILIES) == column:
                withheld.append((appearance, family))
                continue
            controls = source_rng.standard_normal((TRAJECTORIES_PER_CELL, 4))
            source[family].append(simulate(controls, family))
            admitted.append((appearance, family))

    start = perf_counter()
    coefficients = {family: fit(source[family]) for family in FAMILIES}
    fit_ms = (perf_counter() - start) * 1000
    pooled = fit([path for paths in source.values() for path in paths])
    constant = torch.zeros_like(pooled)
    constant[2:4] = torch.eye(2)
    rows, builds, previews, positions = [], [], [], []
    for appearance, family in withheld:
        donor = donors / f"{appearance}.pt"
        start = perf_counter()
        glyph = torch.jit.load(str(donor), map_location="cpu").eval()
        load_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        model = VideoGenerator(glyph, coefficients[family]).eval()
        assembly_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        model_path = weight_dir / f"{appearance}_{family}.pt"
        torch.jit.script(model).save(str(model_path))
        export_ms = (perf_counter() - start) * 1000
        reloaded = torch.jit.load(str(model_path), map_location="cpu").eval()

        latent = torch.randn(TEST_COUNT, LATENT_SIZE, generator=test_rng)
        reference = simulate(latent[:, 10:].double().numpy(), family).float()
        reference_video = model.render_positions(latent[:, :10], reference)
        prediction = reloaded(latent)
        torch.testing.assert_close(prediction, model(latent), rtol=0, atol=0)
        assert prediction.shape == (TEST_COUNT, FRAME_COUNT, FRAME_SIZE, FRAME_SIZE, 3)
        assert torch.isfinite(prediction).all() and prediction.min() >= 0 and prediction.max() <= 1
        for method, coefficient in (("assembled", coefficients[family]), ("pooled_motion", pooled),
                                    ("constant_velocity", constant)):
            comparator = reloaded if method == "assembled" else VideoGenerator(glyph, coefficient).eval()
            path = comparator.positions(latent[:, 10:])
            rgb = prediction if method == "assembled" else comparator(latent)
            rows.append({"appearance": appearance, "motion": family, "method": method,
                         "clips": TEST_COUNT, **errors(path, rgb, reference, reference_video, model.background)})

        preview_latent = torch.randn(1, LATENT_SIZE, generator=preview_rng)
        previews.append(reloaded(preview_latent)[0].mul(255).round().byte().numpy())
        positions.append(reloaded.positions(preview_latent[:, 10:])[0].numpy())
        builds.append({"appearance": appearance, "motion": family, "appearance_load_ms": load_ms,
                       "assembly_ms": assembly_ms, "script_save_ms": export_ms,
                       "single_clip_cpu_ms": measure_ms(lambda: reloaded(preview_latent)),
                       "serialized_bytes": model_path.stat().st_size,
                       "donor_sha256": hashlib.sha256(donor.read_bytes()).hexdigest()})

    metrics = [name for name in rows[0] if name.endswith("rmse") or name.endswith("_px")]
    average = {method: {name: float(np.mean([row[name] for row in rows if row["method"] == method]))
                        for name in metrics} for method in ("assembled", "pooled_motion", "constant_velocity")}
    summary = {"seed": seed, "source_cells": admitted, "withheld_cells": withheld, "fps": 16,
               "shape": [FRAME_COUNT, FRAME_SIZE, FRAME_SIZE, 3], "test_clips_per_cell": TEST_COUNT,
               "trajectories_per_source_cell": TRAJECTORIES_PER_CELL, "source_motion_fit_ms": fit_ms,
               "mean_of_cell_metrics": average, "per_model": builds,
               "timing_medians": {name: median(build[name] for build in builds)
                                  for name in ("appearance_load_ms", "assembly_ms", "script_save_ms",
                                               "single_clip_cpu_ms", "serialized_bytes")},
               "exact_reload_match_for_every_test_clip": True, "device": "cpu", "threads": torch.get_num_threads(),
               "torch_version": torch.__version__, "numpy_version": np.__version__,
               "motion_coefficients_per_family": int(pooled.numel()),
               "preview_selection": "First independent draw per cell, none rejected or replaced"}
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output / "per_cell.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output / "preview_arrays.npz", frames=np.stack(previews), paths=np.stack(positions),
                        names=np.array(withheld))
    print(json.dumps({"metrics": average, "timing": summary["timing_medians"], "fit_ms": fit_ms}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donors", type=Path, default=Path(__file__).resolve().parents[1] / "generation" / "confirmed" / "weights")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    torch.set_num_threads(2)
    warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*TorchScript.*")
    experiment(args.donors, args.output, args.seed)


if __name__ == "__main__":
    main()
