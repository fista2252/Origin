import csv, collections, numpy as np, glob
from scipy import stats
def load(head):
    Z = {}
    for z in range(1, 11):
        r = list(csv.DictReader(open(f"results_rep/{head}_z{z}/metrics.csv")))
        m = collections.defaultdict(list)
        for x in r:
            k = x["method"] + ("/" + x["arm"] if x["method"].startswith("gen") else "")
            m[k].append(float(x["err"]))
        Z[z] = {k: np.mean(v) for k, v in m.items()}
    return Z
for head in ["mlp", "lin"]:
    Z = load(head); keys = sorted(Z[1])
    print(f"\n== {head} heads: zoo-mean err (10 zoos) ==")
    for k in keys: v = np.array([Z[z][k] for z in Z]); print(f"  {k:40s} {v.mean():.3f} ± {v.std(ddof=1):.3f}")
    B = np.array([Z[z]["gen_reg/B"] for z in Z])
    for base in [k for k in keys if k != "gen_reg/B"]:
        o = np.array([Z[z][base] for z in Z]); d = (o - B) / o
        t = stats.t.ppf(.975, 9) * d.std(ddof=1) / np.sqrt(10)
        print(f"  B vs {base:36s} {100*d.mean():+6.1f}%  [{100*(d.mean()-t):+6.1f}, {100*(d.mean()+t):+6.1f}]  zoos B better: {(d>0).sum()}/10")
