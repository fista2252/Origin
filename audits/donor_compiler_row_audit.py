"""Independent row-accounting audit for experiments/09_donor_compiler.

Run from repository root:
    python audits/donor_compiler_row_audit.py
Uses only the committed CSV and JSON summaries; does not load models or train.
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "09_donor_compiler"
rows = list(csv.DictReader((EXP / "results.csv").open(newline="", encoding="utf-8")))
summary = json.loads((EXP / "summary.json").read_text(encoding="utf-8"))

assert len(rows) == 1408, len(rows)
methods = sorted({r["method"] for r in rows})
assert len(methods) == 11, methods
for method in methods:
    n = sum(r["method"] == method for r in rows)
    assert n == 128, (method, n)

expected = {
    ("pair", "32"): (24, 12, 24),
    ("pair", "64"): (24, 12, 24),
    ("triple", "32"): (24, 12, 24),
    ("triple", "64"): (24, 12, 24),
    ("link", "32"): (16, 8, 2),
    ("link", "64"): (16, 8, 3),
}
for (family, support), (trials, groups, passes) in expected.items():
    subset = [r for r in rows if r["family"] == family and r["support"] == support
              and r["method"] == "trained_compiler"]
    assert len(subset) == trials, (family, support, len(subset))
    assert len({r["group"] for r in subset}) == groups
    assert len({r["seed"] for r in subset}) == 2
    observed_passes = sum(float(r["nmse"]) < 0.05 for r in subset)
    assert observed_passes == passes, (family, support, observed_passes)
    values = [float(r["nmse"]) for r in subset]
    median = statistics.median(values)
    reported = summary[f"{family}_{support}"]["trained_compiler"]["median_nmse"]
    assert abs(median - reported) <= 1e-12, (family, support, median, reported)
    print(f"{family:6s} support={support}: trials={trials}, groups={groups}, "
          f"seeds=2, NMSE<0.05={observed_passes}/{trials}, median={median:.12g}")

print(f"PASS: {len(rows)} rows; {len(methods)} methods x 128 rows; "
      "CSV counts, group/seed structure, pass counts and medians match summary.json.")
