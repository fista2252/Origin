#!/usr/bin/env python3
"""Independent arithmetic check of the committed Digits covariance raw rows."""
import csv, math, sys
from collections import defaultdict

path = sys.argv[1]
rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
values = defaultdict(dict)
for row in rows:
    values[(int(row["budget"]), int(row["seed"]))][row["method"]] = float(row["teacher_logit_nmse"])

expected = {
    12: {
        "isotropic": 0.12097790618761196,
        "empirical": 0.10933889560512579,
        "deltas": [-0.015597258111999995, -0.012929823390631187, -0.006389950244827303],
        "wins": 3,
    },
    24: {
        "isotropic": 0.0310721855715673,
        "empirical": 0.02736786614865977,
        "deltas": [0.0017875272608212991, -0.004378271248610999, -0.008522214280932895],
        "wins": 2,
    },
}
seeds = [8117, 8123, 8129]
for budget, target in expected.items():
    iso = [values[(budget, s)]["isotropic_gaussian"] for s in seeds]
    emp = [values[(budget, s)]["empirical_full"] for s in seeds]
    deltas = [e - i for e, i in zip(emp, iso)]
    assert all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
               for a, b in zip(deltas, target["deltas"])), (budget, deltas)
    assert math.isclose(sum(iso)/3, target["isotropic"], rel_tol=0, abs_tol=1e-12)
    assert math.isclose(sum(emp)/3, target["empirical"], rel_tol=0, abs_tol=1e-12)
    assert sum(d < 0 for d in deltas) == target["wins"]
    print(f"budget={budget} iso_mean={sum(iso)/3:.15f} "
          f"empirical_mean={sum(emp)/3:.15f} "
          f"mean_delta={sum(deltas)/3:.15f} wins={target['wins']}/3")
print(f"PASS: checked {len(rows)} raw rows; no model training performed")
