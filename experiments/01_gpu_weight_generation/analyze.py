"""Summarize results/metrics.csv -> results/summary.md (all numbers computed, none typed by hand)."""
import csv, json
from collections import defaultdict
import numpy as np

rows = list(csv.DictReader(open("results/metrics.csv")))
meta = json.load(open("results/results.json"))
TEST, VAL, EXT = ["0.3", "0.5", "0.9"], ["0.1", "0.7"], ["1.2"]
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
out = []
P = lambda *a: out.append(" ".join(str(v) for v in a))

def key(r): return (r["method"], r["arm"])
# per (method,arm) -> per seed -> mean over test conds of mean over samples
cell = defaultdict(list)
for r in rows: cell[(key(r), r["seed"], r["a"])].append(float(r["nmse"]))
methods = sorted({key(r) for r in rows})
def seed_scores(m, conds):
    seeds = sorted({s for (k, s, a) in cell if k == m})
    return {s: np.mean([np.mean(cell[(m, s, a)]) for a in conds]) for s in seeds if all((m, s, a) in cell for a in conds)}
def per_cond(m, a):
    return np.mean([np.mean(v) for (k, s, aa), v in cell.items() if k == m and aa == a])
q_ref = np.mean([per_cond(("ref_conventional", "-"), a) for a in TEST])
q_rand = np.mean([per_cond(("random_init", "-"), a) for a in TEST])

P("## Results (test conditions a=0.3,0.5,0.9; NMSE, lower is better)\n")
P("| Method | Arm | Test NMSE mean | ± sd over gen seeds | median sample | worst sample | Quality | per-cond 0.3/0.5/0.9 | val NMSE | extrap a=1.2 |")
P("|---|---|---|---|---|---|---|---|---|---|")
summary = {}
for m in methods:
    ss = seed_scores(m, TEST)
    if not ss: continue
    v = np.array(list(ss.values()))
    allsamp = [float(r["nmse"]) for r in rows if key(r) == m and r["a"] in TEST]
    qual = (q_rand - v.mean()) / (q_rand - q_ref)
    pc = "/".join(f"{per_cond(m, a):.3f}" for a in TEST)
    val = np.mean([per_cond(m, a) for a in VAL])
    ext = per_cond(m, "1.2") if any(key(r) == m and r["a"] == "1.2" for r in rows) else float("nan")
    summary[m] = v
    P(f"| {m[0]} | {m[1]} | {v.mean():.4f} | {v.std(ddof=1) if len(v) > 1 else 0:.4f} | {np.median(allsamp):.4f} | {max(allsamp):.4f} | {qual:.3f} | {pc} | {val:.4f} | {ext:.4f} |")

P("\n## Paired arm comparisons (same generator seed; relative improvement = (base - B)/base; 95% t-interval over seeds)\n")
P("| Generator | Comparison | mean rel. improvement | 95% CI | per-seed |")
P("|---|---|---|---|---|")
for g in ["gen_reg", "gen_diffx0"]:
    for tgt, base in [("B", "A1"), ("B", "A2"), ("B", "C"), ("B", "C_shuf"), ("B_tl", "A2"), ("B_tl", "C"), ("B_tl", "C_shuf"), ("D", "A2"), ("C", "A2")]:
        b, t = seed_scores((g, base), TEST), seed_scores((g, tgt), TEST)
        s = sorted(set(b) & set(t))
        if len(s) < 2: continue
        d = np.array([(b[k] - t[k]) / max(b[k], 1e-8) for k in s])
        h = T95[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
        P(f"| {g} | {tgt} vs {base} | {100*d.mean():+.1f}% | [{100*(d.mean()-h):+.1f}%, {100*(d.mean()+h):+.1f}%] | {', '.join(f'{100*x:+.1f}' for x in d)} |")

P("\n## Memorization / novelty (diffusion samples, test conditions)\n")
P("nn_dist_ratio = L2 distance (aligned, standardized) to nearest training target checkpoint / median seed-to-seed nearest-neighbour distance in the training zoo. ~1 = as far as an independent run; <<1 = near-copy.\n")
P("| Arm | median ratio | 10th pct | frac < 0.5 | frac < 0.2 |")
P("|---|---|---|---|---|")
nov = defaultdict(list)
for n in meta["novelty"]:
    if n["kind"] == "diffx0" and f'{n["a"]}' in TEST: nov[n["arm"]].append(n["nn_dist_ratio"])
for arm, v in sorted(nov.items()):
    v = np.array(v)
    P(f"| {arm} | {np.median(v):.3f} | {np.percentile(v, 10):.3f} | {(v < .5).mean():.2f} | {(v < .2).mean():.2f} |")

P("\n## Compute (measured on this machine)\n")
P(f"zoo: {meta['zoo_time_s']:.1f}s, peak alloc {meta['zoo_peak_mb']:.0f} MB")
for kind in ["reg", "diff", "diffx0"]:
    g = [v for k, v in meta["gen_meta"].items() if k.startswith(kind + "/")]
    if g:
        P(f"{kind}: params {g[0]['params']:,}; train {np.mean([x['train_s'] for x in g]):.1f}s/run (n={len(g)}); "
          f"gen {1000*np.mean([x['gen_s_per_sample'] for x in g]):.2f} ms/sample; peak alloc {max(x['peak_alloc_mb'] or 0 for x in g):.0f} MB, "
          f"reserved {max(x['peak_reserved_mb'] or 0 for x in g):.0f} MB; total {sum(x['train_s'] for x in g)/60:.1f} min")
open("results/summary.md", "w").write("\n".join(out))
print("\n".join(out))
