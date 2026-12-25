"""Exp 59 analysis: python analyze.py. Reads Exp 58 results (library rows) + results_combo.csv + results_ft*.csv."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
E58 = list(csv.DictReader(open(HERE.parent / "58_library_vs_foundation" / "results.csv")))
COMBO = list(csv.DictReader(open(HERE / "results_combo.csv")))
FT = [r for p in ([HERE / "results_ft.csv"] if (HERE / "results_ft.csv").is_file() else sorted(HERE.glob("results_ft_*.csv"))) for r in csv.DictReader(open(p))]
LIB = "top3_cv_concat"
METHODS = ["select_cv", "foundation_linear", "foundation_finetune", "ft_selected", "ft_top3_ensemble", LIB]

b = defaultdict(dict)                                  # (ds, shot, draw) -> method -> bacc
for r in E58 + COMBO:
    if r["method"] in METHODS:
        b[(r["dataset"], r["shot"], r["draw"])][r["method"]] = float(r["bacc"])
eps = sorted(k for k, v in b.items() if all(m in v for m in METHODS))
DS = sorted({k[0] for k in eps}); SHOTS = sorted({k[1] for k in eps}, key=int)
print(f"{len(eps)} complete episodes of 54; {len(FT)} fine-tune jobs\n")

# integrity: frozen linear probe re-scored inside each job vs Exp 58 'single' row
d = [abs(float(r["lin_bacc"]) - float(r["e58_lin_bacc"])) for r in FT if r["e58_lin_bacc"] not in ("", "nan")]
ok = sum(x <= .01 for x in d)
print(f"I0 integrity: linear probe within 0.01 of Exp 58 in {ok}/{len(d)} jobs (max diff {max(d):.4f})", "PASS" if ok >= .95 * len(d) else "FAIL -> data mismatch, results void")

print("\nMean balanced accuracy over shots and draws")
print(f"{'dataset':10s}" + "".join(f"{m[:16]:>18s}" for m in METHODS))
for ds in DS + ["MEAN"]:
    ks = [k for k in eps if ds in ("MEAN", k[0])]
    print(f"{ds:10s}" + "".join(f"{mean(b[k][m] for k in ks):18.3f}" for m in METHODS))
print("\nBy shot (all datasets)")
for s in SHOTS:
    ks = [k for k in eps if k[1] == s]
    print(f"  {s:>3s}-shot" + "".join(f"{mean(b[k][m] for k in ks):18.3f}" for m in METHODS))

def ds_wins(other):
    return sum(mean(b[k][LIB] for k in eps if k[0] == ds) > mean(b[k][other] for k in eps if k[0] == ds) for ds in DS)
g1, g2 = ds_wins("ft_top3_ensemble"), ds_wins("ft_selected")
five = [k for k in eps if k[1] == "5"]; g3 = sum(b[k][LIB] > b[k]["ft_top3_ensemble"] for k in five)
print("\nPre-registered gates")
print(f"  {'PASS' if g1 >= 4 else 'FAIL'}  G1 library beats fine-tuned top-3 ensemble (same 3 models at inference): {g1}/6 datasets (need 4)")
print(f"  {'PASS' if g2 >= 4 else 'FAIL'}  G2 library beats fine-tuned selected model: {g2}/6 datasets (need 4)")
print(f"  {'PASS' if g3 >= 12 else 'FAIL'}  G3 at 5-shot library beats fine-tuned ensemble: {g3}/{len(five)} episodes (need 12)")
for s in SHOTS:
    ks = [k for k in eps if k[1] == s]
    print(f"     {s}-shot: library minus ft_top3_ensemble {mean(b[k][LIB] - b[k]['ft_top3_ensemble'] for k in ks):+.3f}, "
          f"minus ft_selected {mean(b[k][LIB] - b[k]['ft_selected'] for k in ks):+.3f}, wins {sum(b[k][LIB] > b[k]['ft_top3_ensemble'] for k in ks)}/{len(ks)}")

t = [float(r["train_sec"]) for r in FT]
print(f"\nCompute: fine-tuning {mean(t):.0f} s per model on a T4 (x3 for the ensemble); the library trains only ridge heads on cached features"
      f" (frozen forward passes of 24 models on the support set). Inference: library and ensemble both run the same 3 models.")
