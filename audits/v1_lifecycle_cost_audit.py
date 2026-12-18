#!/usr/bin/env python3
"""Recompute protocol row accounting and lifecycle diagnostics from summary.json."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "experiments" / "09_donor_compiler" / "summary.json"
CELLS = ("pair_32", "pair_64", "triple_32", "triple_64", "link_32", "link_64")
METHODS = 11
EXPECTED_EPISODES = {"pair_32": 24, "pair_64": 24, "triple_32": 24,
                     "triple_64": 24, "link_32": 16, "link_64": 16}


def main():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    total_rows = 0
    for cell in CELLS:
        view = summary[cell]
        names = set(view)
        assert len(names) == METHODS, (cell, len(names), sorted(names))
        counts = {item["episodes"] for item in view.values()}
        assert counts == {EXPECTED_EPISODES[cell]}, (cell, counts)
        rows = next(iter(counts)) * len(names)
        total_rows += rows
        print(f"{cell}: {next(iter(counts))} episodes × {len(names)} methods = {rows} rows")
    assert total_rows == 1408, total_rows
    print(f"Total method rows implied by frozen design: {total_rows}")

    for cell in ("main_32", "main_64"):
        view = summary[cell]
        origin = view["trained_compiler"]
        baseline = view["support_mlp"]
        amortized = origin["conservative_amortized_build_ms"]["10000"]
        origin_total = amortized + origin["median_cpu_query_ms"]
        baseline_total = baseline["median_fit_ms"] + baseline["median_cpu_query_ms"]
        ratio = baseline_total / origin_total
        print(
            f"{cell}: ORIGIN={origin_total:.6f} ms "
            f"(build={amortized:.6f}, query={origin['median_cpu_query_ms']:.6f}); "
            f"support-MLP={baseline_total:.6f} ms; ratio={ratio:.6f}x"
        )
        assert ratio < 10.0, (cell, ratio)

    assert abs(
        (summary["main_32"]["support_mlp"]["mean_nmse"]) - 1.1503578522506315
    ) < 1e-12
    assert abs(
        (summary["main_64"]["support_mlp"]["mean_nmse"]) - 0.9579242305023333
    ) < 1e-12
    print("Audit checks passed. Ratios are diagnostics, not a matched-quality V1 gate.")


if __name__ == "__main__":
    main()
