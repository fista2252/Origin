"""Exp 60 analysis: python analyze.py [results.csv]. Prints tables and the pre-registered gates (README)."""
import csv, sys
from collections import defaultdict
from pathlib import Path
from statistics import median

R = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("results.csv"))))
for r in R:
    r["nmse"] = float(r["nmse"])
SEEDS = sorted({r["seed"] for r in R}, key=int)
ATOMS = ["pca", "dict", "neuron", "atom_algebra"]
CMP = ATOMS + ["neuron_shuffled", "random", "mt_feat", "mt_finetune", "rbf_src", "rbf_loo", "poly_loo", "mlp_scratch"]

cell = defaultdict(list)          # (task, n, method, seed) -> nmse list
for r in R:
    cell[(r["task"], r["n"], r["method"], r["seed"])].append(r["nmse"])


def med(task, n, m, seed=None):
    v = [x for s in ([seed] if seed else SEEDS) for x in cell.get((task, str(n), m, s), [])]
    return median(v) if v else float("nan")


def wins(task, ns, a, b):
    """seeds where method a (median over targets and ns) beats method b."""
    f = lambda m, s: median([x for n in ns for x in cell.get((task, str(n), m, s), [])] or [float("nan")])
    return sum(f(a, s) < f(b, s) for s in SEEDS)


def pool(tasks, m, s):
    return median([x for t in tasks for n in ("16", "32") for x in cell[(t, n, m, s)]])


def best_atom(task, ns, seed):
    return min(ATOMS, key=lambda m: median([x for n in ns for x in cell.get((task, str(n), m, seed), [])] or [9e9]))


print(f"{len(R)} rows, {len(SEEDS)} seeds\n\nMedian NMSE (lower is better; 1.0 = predicting the mean)")
for task in ("A_in_family", "B_held_family", "C_compose"):
    print(f"\n{task:15s}" + "".join(f"{m[:11]:>12s}" for m in CMP))
    for n in (8, 16, 32, 64):
        print(f"  n={n:<11d}" + "".join(f"{med(task, n, m):12.3f}" for m in CMP))

S = len(SEEDS); need = -(-2 * S // 3)
print(f"\nPre-registered gates (pass = at least {need}/{S} seeds; n = 16 and 32 pooled unless stated)")
gates = []
def gate(name, w, note=""):
    gates.append((name, w >= need)); print(f"  {'PASS' if w >= need else 'FAIL'}  {name}: {w}/{S} {note}")

gate("G1 in-family reuse: pca beats rbf_loo and mlp_scratch on A",
     sum(med("A_in_family", 16, "pca", s) < min(med("A_in_family", 16, "rbf_loo", s), med("A_in_family", 16, "mlp_scratch", s)) for s in SEEDS), "(n=16)")
for task, g in (("B_held_family", "G2 held-out families"), ("C_compose", "G3 composition")):
    w = 0
    for s in SEEDS:
        b = best_atom(task, (16, 32), s)
        f = lambda m: median(cell[(task, "16", m, s)] + cell[(task, "32", m, s)])
        w += f(b) < min(f("rbf_loo"), f("poly_loo"), f("mlp_scratch"))
    gate(f"{g}: best atom library beats best generic fitter on {task[0]}", w, "(best atom chosen per seed: optimistic)")
gate("G4 atom algebra beats plain PCA atoms on C", wins("C_compose", (16, 32), "atom_algebra", "pca"))
gate("G5 neuron atoms are real: neuron beats neuron_shuffled on A+C",
     sum(pool(("A_in_family", "C_compose"), "neuron", s) < pool(("A_in_family", "C_compose"), "neuron_shuffled", s) for s in SEEDS))
gate("G6 atoms beat conventional transfer: pca beats mt_finetune on B+C",
     sum(pool(("B_held_family", "C_compose"), "pca", s) < pool(("B_held_family", "C_compose"), "mt_finetune", s) for s in SEEDS))

# E_mdl: smallest network (params) reaching median NMSE <= 0.1
print("\nE_mdl: parameters of smallest 1-hidden-layer tanh net with median NMSE <= 0.1 (n=64)")
mdl = defaultdict(list)
for r in R:
    if r["task"] == "E_mdl":
        mdl[(r["kind"], r["method"])].append((r["nmse"], int(r["params"])))
mdl_pass = []
for kind in ("in", "held"):
    out = {}
    for fam in ("neuron_k", "scratch_w"):
        ok = [(median(p for _, p in v), median(x for x, _ in v)) for (k, m), v in mdl.items() if k == kind and m.startswith(fam)]
        good = [p for p, e in ok if e <= .1]
        out[fam] = min(good) if good else None
        print(f"  {kind:4s} {fam:10s}: " + "  ".join(f"{p:.0f}p:{e:.3f}" for p, e in sorted(ok)) + f"  -> smallest ok: {out[fam]}")
    mdl_pass.append(out["neuron_k"] is not None and (out["scratch_w"] is None or out["neuron_k"] < out["scratch_w"]))
gates.append(("G7 MDL held families", mdl_pass[1]))
print(f"  {'PASS' if mdl_pass[1] else 'FAIL'}  G7 neuron atoms reach NMSE<=0.1 on held families with fewer parameters than scratch")

print("\nE_scale: median NMSE at n=32 by library size S and atoms K (in / held families)")
sc = defaultdict(list)
for r in R:
    if r["task"] == "E_scale":
        sc[(r["method"], r["kind"])].append(r["nmse"])
for name in ("pca", "random"):
    for S_ in (20, 60, 180, 540):
        line = [f"{median(sc[(f'{name}_S{S_}_K{K}', k)]):.3f}" if sc[(f'{name}_S{S_}_K{K}', k)] else "  -  " for k in ("in", "held") for K in (4, 8, 16, 24)]
        print(f"  {name:6s} S={S_:<4d} in K4/8/16/24: {' '.join(line[:4])}   held: {' '.join(line[4:])}")

print("\nSUMMARY:", ", ".join(f"{g.split(':')[0]} {'PASS' if ok else 'FAIL'}" for g, ok in gates))
print("Headline claim (atoms transfer beyond their source grammar) needs G2 AND G3 AND G6.")
