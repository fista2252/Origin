"""Apply the frozen PROTOCOL.md gate to bank*/results.csv and write analysis.json."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GATE = ("random_compiler", "unrelated_compiler")
OTHERS = ("single_donor_retrieval", "raw_rbf", "donor_rbf", "donor_cubic_kernel", "support_mlp", "opus_bayes", "opus_pursuit")
banks = sorted(HERE.glob("bank*/results.csv"))
out = {"banks": len(banks), "per_bank": {}, "gate": {}, "secondary_banks_won": {}}
deltas = {}
for path in banks:
    rows = list(csv.DictReader(path.open()))
    b = path.parent.name
    out["per_bank"][b] = {}
    for n in ("32", "64"):
        main = [r for r in rows if r["support"] == n and r["family"] != "link"]
        key = lambda r: (r["family"], r["seed"], r["group"])
        by = {}
        for r in main:
            by.setdefault(r["method"], {})[key(r)] = float(r["nmse"])
        tc = by["trained_compiler"]
        stats = {"trained_median_nmse": float(np.median(list(tc.values()))),
                 "trained_below_0_05": int(sum(v < 0.05 for v in tc.values())),
                 "exact_group": int(sum(int(r["exact_group"]) for r in main if r["method"] == "trained_compiler")),
                 "episodes": len(tc)}
        for m in GATE + OTHERS:
            d = float(np.median([by[m][k] - tc[k] for k in tc]))
            stats[f"median_delta_{m}"] = d
            deltas.setdefault((m, n), []).append(d)
        link = [float(r["nmse"]) for r in rows if r["support"] == n and r["family"] == "link" and r["method"] == "trained_compiler"]
        stats["link_trained_median_nmse"] = float(np.median(link))
        out["per_bank"][b][n] = stats
for (m, n), ds in deltas.items():
    won = int(sum(d > 0 for d in ds))
    (out["gate"] if m in GATE else out["secondary_banks_won"])[f"{m}_n{n}"] = {"banks_won": won, "of": len(ds), "median_deltas": ds}
out["primary_gate_pass"] = len(banks) == 5 and all(v["banks_won"] == 5 for v in out["gate"].values())
(HERE / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({k: out[k] for k in ("banks", "primary_gate_pass")}),
      {k: v["banks_won"] for k, v in {**out["gate"], **out["secondary_banks_won"]}.items()})
