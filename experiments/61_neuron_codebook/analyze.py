"""Exp 61 analysis: python analyze.py [results.csv]. K_needed = smallest codebook size with mean accuracy drop <= TOL points."""
import csv, math, sys
from collections import defaultdict
from pathlib import Path

TOL = 1.0
R = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("results.csv"))))
d = defaultdict(dict)                         # (dataset, rep, layer, mode, split) -> {(m, K): drop}
for r in R:
    d[(r["dataset"], int(r["rep"]), int(r["layer"]), r["mode"], r["split"])][(int(r["m"]), int(r["K"]))] = float(r["drop"])
MMAX = max(int(r["m"]) for r in R if r["mode"] == "random")
KMAX = max(int(r["K"]) for r in R if r["mode"] != "subspace")


def kneed(key, m):
    ok = [K for (mm, K), dr in d[key].items() if mm == m and dr <= TOL]
    return min(ok) if ok else math.inf


groups = sorted({k[:2] for k in d})
print(f"{len(R)} rows; K_needed = smallest K with accuracy drop <= {TOL} pt; inf = not reached up to K={KMAX}\n")
res = defaultdict(list)                       # gate -> list of (dataset, pass)
for ds, rep in groups:
    print(f"== {ds} rep {rep}")
    for l in (1, 2, 3):
        a, u = (ds, rep, l, "aligned", "in"), (ds, rep, l, "unaligned", "in")
        ms = sorted({m for m, _ in d[a]})
        ka = {m: kneed(a, m) for m in ms}; ku = {m: kneed(u, m) for m in ms}
        ratio = ka[MMAX] / (MMAX * ka[1]) if ka[1] < math.inf else math.inf
        ratio_u = ku[MMAX] / (MMAX * ku[1]) if ku[1] < math.inf else math.inf
        fin = [(m, k) for m, k in ka.items() if k < math.inf]
        slope = (math.log(fin[-1][1]) - math.log(fin[0][1])) / (math.log(fin[-1][0]) - math.log(fin[0][0])) if len(fin) > 1 and fin[-1][0] > fin[0][0] else float("nan")
        kh = ka[MMAX]
        held = d[(ds, rep, l, "aligned", "held")].get((max(m for m, _ in d[(ds, rep, l, "aligned", "held")]), kh), math.nan) if kh < math.inf else math.nan
        rnd = d[(ds, rep, l, "random", "in")].get((MMAX, kh), math.nan) if kh < math.inf else math.nan
        print(f"  layer {l}: K_needed aligned " + " ".join(f"m{m}:{ka[m]}" for m in ms) + f" | unaligned m{MMAX}:{ku[MMAX]} m1:{ku[1]}")
        print(f"           ratio K({MMAX})/({MMAX}*K(1)) aligned {ratio:.3f} unaligned {ratio_u:.3f} | growth exponent {slope:.2f}"
              f" | held-out drop at K={kh}: {held} | random-codebook drop: {rnd}")
        sk = (ds, rep, l, "subspace", "in")
        rn = kneed(sk, MMAX)
        cb_bits = math.log2(ka[MMAX]) + 16 if ka[MMAX] < math.inf else math.inf
        sub_bits = 16 * rn
        sh = d[(ds, rep, l, "subspace", "held")]
        sub_held = sh.get((max(m for m, _ in sh), rn), math.nan) if rn < math.inf and sh else math.nan
        print(f"           bits/neuron: codebook {cb_bits:.1f} (K={ka[MMAX]}) vs shared subspace {sub_bits} (r={rn}, held drop {sub_held})"
              f" (fp32 original: 32 x (fan-in + 1))")
        if l >= 2:
            res["G4 codebook beats shared subspace: fewer bits per neuron at <= 1 pt drop (layers 2-3)"].append((ds, cb_bits < sub_bits))
            res["G1 shared codebook: ratio <= 0.2 (layers 2-3)"].append((ds, ratio <= .2))
            res["G2 alignment matters: aligned K <= 0.5 x unaligned K (layers 2-3)"].append((ds, ka[MMAX] <= .5 * (ku[MMAX] if ku[MMAX] < math.inf else 2 * KMAX)))
            res["G3 unseen models fit the codebook: held-out drop <= 2 pt (layers 2-3)"].append((ds, held == held and held <= 2.0))
        res["G0 sanity: random codebook drop > 5 pt at the same K"].append((ds, rnd == rnd and rnd > 5))

print("\nPre-registered gates: pass = holds in at least 2/3 of (rep, layer) cases on EVERY dataset")
summary = []
for g, v in res.items():
    per = {ds: (sum(p for dd, p in v if dd == ds), sum(1 for dd, _ in v if dd == ds)) for ds in sorted({x for x, _ in v})}
    ok = all(p * 3 >= 2 * n for p, n in per.values())
    summary.append((g.split(":")[0], ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {g}: " + ", ".join(f"{ds} {p}/{n}" for ds, (p, n) in per.items()))
print("\nSUMMARY:", ", ".join(f"{g} {'PASS' if ok else 'FAIL'}" for g, ok in summary))
print("Headline (trained networks share a small neuron vocabulary in deeper layers) needs G1 AND G3.")
print("Novelty over the known shared-subspace result (Universal Weight Subspace, 2025) additionally needs G4.")
