"""Summarise results_world*.csv and apply the frozen gate."""
import csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
rows = [r for p in sorted(HERE.glob("results_world*.csv")) for r in csv.DictReader(p.open())]
worlds = sorted({int(r["world"]) for r in rows})
summary, table = {}, []
for w in worlds:
    for n in (32, 64):
        base = {(r["family"], r["seed"], r["group"]): float(r["nmse"]) for r in rows
                if int(r["world"]) == w and int(r["support"]) == n and int(r["K"]) == 0}
        for k in (0, 12, 36):
            s = [r for r in rows if int(r["world"]) == w and int(r["support"]) == n and int(r["K"]) == k]
            e = np.array([float(r["nmse"]) for r in s])
            d = np.array([float(r["nmse"]) - base[(r["family"], r["seed"], r["group"])] for r in s])
            item = {"episodes": len(s), "exact": sum(int(r["exact_group"]) for r in s),
                    "distractor_intrusions": sum(int(r["distractor_selected"]) for r in s),
                    "below_0_05": int((e < 0.05).sum()), "median_nmse": float(np.median(e)),
                    "mean_nmse": float(e.mean()), "median_paired_delta_vs_K0": float(np.median(d)),
                    "max_nmse": float(e.max()),
                    "exact_pair": sum(int(r["exact_group"]) for r in s if r["family"] == "pair"),
                    "exact_triple": sum(int(r["exact_group"]) for r in s if r["family"] == "triple")}
            summary[f"w{w}_n{n}_K{k}"] = item
            table.append((w, n, k, item))
gate = {}
for w in worlds:
    k0, k36 = summary[f"w{w}_n64_K0"], summary[f"w{w}_n64_K36"]
    gate[w] = {"primary": k36["exact"] >= 0.8 * k0["exact"], "secondary": k36["below_0_05"] >= 0.8 * k0["below_0_05"]}
p = sum(g["primary"] for g in gate.values()); s = sum(g["secondary"] for g in gate.values())
nw = len(worlds)
status = "PASS" if p == nw == s == 3 else "PARTIAL" if (p == 3 or p == 2) else "FAIL"
out = {"summary": summary, "gate": {str(k): v for k, v in gate.items()}, "status": status}
(HERE / "summary.json").write_text(json.dumps(out, indent=1))
print("world n K | exact/48 (pair,triple) | intrusions | <0.05 | median NMSE | mean NMSE | med dNMSE vs K0")
for w, n, k, i in table:
    print(f"{w} {n} {k:2d} | {i['exact']:2d} ({i['exact_pair']},{i['exact_triple']}) | {i['distractor_intrusions']:2d} | "
          f"{i['below_0_05']:2d} | {i['median_nmse']:.4f} | {i['mean_nmse']:.4f} | {i['median_paired_delta_vs_K0']:+.5f}")
print(json.dumps(out["gate"]), status)
