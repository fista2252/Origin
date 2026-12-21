"""Exp 58 summary and pre-registered verdict. Usage: python analyze.py results.csv"""
import csv, sys
from collections import defaultdict
from statistics import mean

R = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results.csv")))
acc = defaultdict(list)
for r in R:
    if r["method"] != "single":
        acc[(r["dataset"], int(r["shot"]), r["method"])].append(float(r["bacc"]))
M = ["select_cv", "select_logme", "foundation_linear", "foundation_finetune", "top3_cv_concat", "top3_logme_concat",
     "all_concat", "stack_all", "oracle_single"]
DS = sorted({k[0] for k in acc}); SH = sorted({k[1] for k in acc})
print(f"Mean balanced accuracy over draws ({len(R)} rows)\n")
print(f"{'dataset':9s} {'shot':>4s} " + " ".join(f"{m[:14]:>14s}" for m in M))
for d in DS:
    for s in SH:
        if (d, s, "select_cv") in acc:
            print(f"{d:9s} {s:4d} " + " ".join(f"{mean(acc[(d, s, m)]):14.4f}" if (d, s, m) in acc else f"{'-':>14s}" for m in M))

# Pre-registered test (README): library method vs the best of the single-model baselines, per dataset, mean over shots.
BASE = ["select_cv", "foundation_linear", "foundation_finetune"]
for lib in ["top3_cv_concat", "stack_all"]:
    wins = 0
    print(f"\n{lib} vs max({', '.join(BASE)}):")
    for d in DS:
        sh = [s for s in SH if all((d, s, m) in acc for m in BASE + [lib])]
        if not sh:
            print(f"  {d}: incomplete"); continue
        L = mean(mean(acc[(d, s, lib)]) for s in sh)
        B = max(mean(mean(acc[(d, s, m)]) for s in sh) for m in BASE)
        wins += L > B
        print(f"  {d:9s} library {L:.4f}  best baseline {B:.4f}  diff {L - B:+.4f}")
    print(f"  -> {lib} wins {wins}/{len(DS)} datasets: {'PASS' if wins >= 4 else 'FAIL'} (gate: >= 4 of 6)")
