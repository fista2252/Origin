"""Apply the frozen gates of PROTOCOL.md to results_seed*.csv; write summary.json and summary.csv."""

import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for path in sorted(glob.glob(os.path.join(HERE, "results_seed*.csv"))):
    with open(path) as f:
        rows += list(csv.DictReader(f))
probe = {}
for path in sorted(glob.glob(os.path.join(HERE, "probe_seed*.json"))):
    m = json.load(open(path))
    probe[m["seed"]] = {k: v["median"] for k, v in m["conditions"].items()}
seeds = sorted(probe)

# per (seed, n, cond, method) -> vector over episodes in a fixed order
vec = defaultdict(dict)
for r in rows:
    key = (int(r["seed"]), int(r["support"]), r["condition"], r["method"])
    vec[key][(r["family"], r["task_seed"], r["group"])] = (float(r["nmse"]), r["exact_group"])


def arr(s, n, c, m):
    d = vec[(s, n, c, m)]
    keys = sorted(d)
    return np.array([d[k][0] for k in keys]), [d[k][1] for k in keys]


def D(s, n, c, base):  # median paired (baseline - compiler)
    comp, _ = arr(s, n, c, "compiler")
    if base in ("support_mlp", "raw_rbf", "exact_compiler"):
        b, _ = arr(s, n, "none", base)
    else:
        b, _ = arr(s, n, c, base)
    return float(np.median(b - comp))


table = []
for s in seeds:
    for n in (32, 64):
        for c, pm in probe[s].items():
            comp, ex = arr(s, n, c, "compiler")
            drbf, _ = arr(s, n, c, "donor_rbf")
            mlp, _ = arr(s, n, "none", "support_mlp")
            rbf, _ = arr(s, n, "none", "raw_rbf")
            exact, _ = arr(s, n, "none", "exact_compiler")
            table.append({
                "seed": s, "support": n, "condition": c, "probe_median": pm, "episodes": len(comp),
                "compiler_median": float(np.median(comp)), "compiler_below_0_05": int((comp < 0.05).sum()),
                "exact_group": int(sum(int(e) for e in ex)),
                "donor_rbf_median": float(np.median(drbf)),
                "support_mlp_median": float(np.median(mlp)), "raw_rbf_median": float(np.median(rbf)),
                "exact_compiler_median": float(np.median(exact)),
                "D_support_mlp": D(s, n, c, "support_mlp"), "D_raw_rbf": D(s, n, c, "raw_rbf"),
                "D_donor_rbf": D(s, n, c, "donor_rbf"),
                "wins_vs_support_mlp": int((comp < mlp).sum()), "wins_vs_raw_rbf": int((comp < rbf).sum()),
            })

lookup = {(t["seed"], t["support"], t["condition"]): t for t in table}
cstar = {}
for s in seeds:
    clean = {c: pm for c, pm in probe[s].items() if c.startswith("T") and "noise" not in c and c != "T0"}
    cstar[s] = min(clean, key=lambda c: abs(math.log(clean[c] / 0.05)))

g1 = all(lookup[(s, 64, cstar[s])]["D_support_mlp"] > 0 and
         lookup[(s, 64, cstar[s])]["compiler_median"] < lookup[(s, 64, cstar[s])]["support_mlp_median"] for s in seeds)
g1b = all(lookup[(s, 64, cstar[s])]["D_raw_rbf"] > 0 for s in seeds)
g2_items = [(s, c) for s in seeds for c, pm in probe[s].items() if "noise" not in c and pm <= 0.2]
g2 = all(lookup[(s, 64, c)]["D_support_mlp"] > 0 for s, c in g2_items)
g3 = all(lookup[(s, 64, "T640_noise1.0")]["D_support_mlp"] > 0 and lookup[(s, 64, "T640_noise1.0")]["D_raw_rbf"] > 0
         for s in seeds)
status = "FAIL" if not g1 else ("PASS" if g1b else "PARTIAL")
summary = {
    "seeds": seeds, "c_star": cstar, "c_star_probe": {s: probe[s][cstar[s]] for s in seeds},
    "c_star_in_band": all(0.02 <= probe[s][cstar[s]] <= 0.125 for s in seeds),
    "G1": g1, "G1b": g1b, "G2": g2, "G2_conditions": g2_items, "G3": g3, "status": status,
    "c_star_rows_64": [lookup[(s, 64, cstar[s])] for s in seeds],
}
with open(os.path.join(HERE, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
with open(os.path.join(HERE, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)

for n in (64, 32):
    print(f"\n=== n={n} ===")
    print(f"{'seed':>4} {'cond':>15} {'probe':>8} {'comp':>8} {'<.05':>5} {'exgrp':>5} {'dRBF':>8} {'MLP':>7} {'rawRBF':>7} {'D_mlp':>7} {'D_raw':>7}")
    for t in table:
        if t["support"] == n:
            print(f"{t['seed']:>4} {t['condition']:>15} {t['probe_median']:8.4f} {t['compiler_median']:8.4f} "
                  f"{t['compiler_below_0_05']:>5} {t['exact_group']:>5} {t['donor_rbf_median']:8.4f} "
                  f"{t['support_mlp_median']:7.3f} {t['raw_rbf_median']:7.3f} {t['D_support_mlp']:7.3f} {t['D_raw_rbf']:7.3f}")
print(json.dumps({k: v for k, v in summary.items() if k != "c_star_rows_64"}, indent=1))
