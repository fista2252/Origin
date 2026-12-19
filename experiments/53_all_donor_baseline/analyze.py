"""Apply the frozen gate (PROTOCOL.md) to results_bank*.csv -> analysis.json + printed tables."""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GATED = ("ridge_lin", "ridge_poly2", "lasso_poly2", "enet_poly2", "ridge_hidden")
BASE = GATED + ("ridge_poly3",)
GROUPS = {"main": ("pair", "triple"), "link": ("link",), "sin_sum": ("sin_sum",), "ratio": ("ratio",),
          "max3": ("max3",), "compose": ("compose",), "unrelated": ("unrelated",)}
rows = [r for b in range(5) for r in csv.DictReader((HERE / f"results_bank{b}.csv").open())]
d = defaultdict(dict)  # (bank,n,method) -> {(family,seed,group): nmse}
for r in rows:
    d[(int(r["bank"]), int(r["support"]), r["method"])][(r["family"], r["seed"], r["group"])] = float(r["nmse"])
out = {"paired_median_diff": {}, "banks_won": {}, "median_nmse": {}}
for g, fams in GROUPS.items():
    for n in (32, 64):
        for m in BASE + ("trained_compiler",):
            meds = []
            for b in range(5):
                c, o = d[(b, n, "trained_compiler")], d[(b, n, m)]
                keys = [k for k in c if k[0] in fams]
                meds.append(float(np.median([o[k] for k in keys])))
                if m != "trained_compiler":
                    out["paired_median_diff"].setdefault(f"{g}|{n}|{m}", []).append(
                        float(np.median([o[k] - c[k] for k in keys])))
            out["median_nmse"][f"{g}|{n}|{m}"] = meds
            if m != "trained_compiler":
                out["banks_won"][f"{g}|{n}|{m}"] = sum(x > 0 for x in out["paired_median_diff"][f"{g}|{n}|{m}"])
gate = [out["paired_median_diff"][f"main|{n}|{m}"][b] > 0 for n in (32, 64) for m in GATED for b in range(5)]
out["gate_cells_positive"] = int(sum(gate)); out["gate_cells"] = len(gate); out["gate_pass"] = all(gate)
# sanity: bank0 compiler vs exp 47
e = [r for r in csv.DictReader((ROOT / "experiments/47_five_bank_replication/bank0/results.csv").open())
     if r["method"] == "trained_compiler"]
ref = {(r["family"], r["seed"], r["group"], int(r["support"])): float(r["nmse"]) for r in e}
mine = {(k[0], k[1], k[2], n): v for n in (32, 64) for k, v in d[(0, n, "trained_compiler")].items() if k in
        {(a, b_, c) for a, b_, c, _ in ref}}
out["sanity_bank0_max_abs_diff_vs_exp47"] = max(abs(mine[k] - ref[k]) for k in ref)
(HERE / "analysis.json").write_text(json.dumps(out, indent=1))
print("gate", out["gate_pass"], out["gate_cells_positive"], "/", out["gate_cells"], "sanity", out["sanity_bank0_max_abs_diff_vs_exp47"])
for g in GROUPS:
    for n in (32, 64):
        c = np.median(out["median_nmse"][f"{g}|{n}|trained_compiler"])
        s = " ".join(f"{m}:{out['banks_won'][f'{g}|{n}|{m}']}/{np.median(out['median_nmse'][f'{g}|{n}|{m}']):.3f}" for m in BASE)
        print(f"{g:9s} n={n} comp={c:.3f} | {s}")
