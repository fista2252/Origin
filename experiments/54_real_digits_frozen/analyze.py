"""Apply the pre-registered gate to results.csv."""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "results.csv")))
TAG = ""
for r in rows:
    r["nmse"] = float(r["nmse"])
BASE = ["random_compiler", "unrelated_compiler", "pixel_ridge", "pixel_logistic", "pixel_rbf", "support_mlp", "donor_ridge", "pixel_donor_ridge"]
key = lambda r: (r["seed"], r["family"], r["task"], r["support"])
by = {}
for r in rows:
    by.setdefault(key(r), {})[r["method"]] = r
out = {"gate_medians": {}, "per_family": {}, "method_medians": {}}
ok_all, ok_donor = True, True
for seed in sorted({r["seed"] for r in rows}, key=int):
    for n in ("32", "64"):
        eps = [v for k, v in by.items() if k[0] == seed and k[3] == n]
        for b in BASE:
            d = [e[b]["nmse"] - e["trained_compiler"]["nmse"] for e in eps if b in e]
            med = float(np.median(d))
            out["gate_medians"][f"seed{seed}_n{n}_{b}"] = {"median_delta": med, "wins": int(np.sum(np.array(d) > 0)), "episodes": len(d)}
            ok_all &= med > 0
            if b in BASE[:2]:
                ok_donor &= med > 0
        tc = [e["trained_compiler"] for e in eps]
        out["method_medians"][f"seed{seed}_n{n}"] = {
            m: float(np.median([e[m]["nmse"] for e in eps if m in e])) for m in ["trained_compiler", "exact_compiler"] + BASE}
        out["method_medians"][f"seed{seed}_n{n}"]["compiler_exact_group_rate"] = float(np.mean([int(r["exact_group"]) for r in tc]))
        out["method_medians"][f"seed{seed}_n{n}"]["compiler_frac_below_0.05"] = float(np.mean([r["nmse"] < 0.05 for r in tc]))
for fam in ("set2", "set3", "weighted3", "gated"):
    for n in ("32", "64"):
        eps = [v for k, v in by.items() if k[1] == fam and k[3] == n]
        for b in ("donor_ridge", "pixel_donor_ridge"):
            for seed in sorted({k[0] for k in by}, key=int):
                d = [e[b]["nmse"] - e["trained_compiler"]["nmse"] for e in eps if e["trained_compiler"]["seed"] == seed]
                out.setdefault("per_family_dense", {})[f"{fam}_n{n}_seed{seed}_{b}"] = {"median_delta": float(np.median(d)), "wins": int(np.sum(np.array(d) > 0)), "episodes": len(d)}
        out["per_family"][f"{fam}_n{n}"] = {
            m: float(np.median([e[m]["nmse"] for e in eps if m in e])) for m in ["trained_compiler", "exact_compiler"] + BASE if m in eps[0]}
        out["per_family"][f"{fam}_n{n}"]["exact_group_rate"] = float(np.mean([int(e["trained_compiler"]["exact_group"]) for e in eps]))
out["gate"] = "PASS" if ok_all else ("PARTIAL" if ok_donor else "FAIL")
(HERE / (f"summary_{TAG}.json" if TAG else "summary.json")).write_text(json.dumps(out, indent=2) + "\n")
print(out["gate"])
for k, v in out["gate_medians"].items():
    print(k, round(v["median_delta"], 4), f'{v["wins"]}/{v["episodes"]}')
for k, v in out["method_medians"].items():
    print(k, {a: round(b, 4) for a, b in v.items()})
for k, v in out["per_family_dense"].items():
    print(k, round(v["median_delta"], 4), f'{v["wins"]}/{v["episodes"]}')
for k, v in out["per_family"].items():
    print(k, {a: round(b, 4) for a, b in v.items()})
