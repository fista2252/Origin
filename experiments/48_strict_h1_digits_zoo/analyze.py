import glob, os, json, csv
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(os.path.join(HERE, "results_*.csv"))):
    rows += list(csv.DictReader(open(f)))
with open(os.path.join(HERE, "results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
seeds = sorted({int(r["seed"]) for r in rows})
acc = defaultdict(list)
for r in rows:
    acc[(r["regime"], r["zoo"], r["method"], int(r["seed"]))].append((float(r["auc"]), float(r["acc"])))
per = {k: np.mean(v, 0) for k, v in acc.items()}
with open(os.path.join(HERE, "per_seed_summary.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["regime", "zoo", "method", "seed", "mean_auc", "mean_acc"])
    for k in sorted(per): w.writerow(list(k) + [f"{per[k][0]:.5f}", f"{per[k][1]:.5f}"])
out = {}
for regime in ("indep", "shared"):
    print(f"\n=== {regime}: mean test AUC (acc) per seed ===")
    keys = sorted({(z, m) for (rg, z, m, s) in per if rg == regime})
    for z, m in keys:
        v = [per[(regime, z, m, s)] for s in seeds]
        print(f"{z:8s} {m:8s} " + " ".join(f"{a:.4f}" for a, _ in v) + f" | mean {np.mean([a for a,_ in v]):.4f} acc {np.mean([b for _,b in v]):.4f}")
    g = lambda z, m: np.array([per[(regime, z, m, s)][0] for s in seeds])
    syn = g("main120", "SYN")
    out[regime] = dict(n_seeds=len(seeds), syn_gt_ret=int((syn > g("main120", "RET")).sum()),
                       syn_gt_interp=int((syn > g("main120", "INTERP")).sum()),
                       het_gt_hom_SYN=int((g("het60", "SYN") > g("hom60", "SYN")).sum()),
                       het_gt_hom_RET=int((g("het60", "RET") > g("hom60", "RET")).sum()),
                       het_gt_hom_INTERP=int((g("het60", "INTERP") > g("hom60", "INTERP")).sum()))
print("\n=== indep main120/ref AUC by target size (pooled over seeds) ===")
bs = defaultdict(list)
for r in rows:
    if r["regime"] == "indep" and r["zoo"] in ("main120", "ref"):
        bs[(r["method"], int(r["size"]))].append(float(r["auc"]))
for m in sorted({k[0] for k in bs}):
    print(f"{m:8s} " + " ".join(f"|S|={s}: {np.mean(bs[(m, s)]):.4f}" for s in (2, 3, 4, 5)))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "gate.json"), "w"), indent=1)
