"""ORIGIN Stage 0-2 pilot. Usage: python run.py [--seeds 5] [--reg-steps N] [--diff-steps N] [--quick]
Writes results/zoo.pt, results/results.json, results/metrics.csv, results/log.txt
"""
import argparse, csv, json, os, platform, time
import numpy as np
import torch
from origin.core import (FAMILIES, NPARAM, SEED_TEST, SEED_VAL, init_params, train_nets, task_fn, nmse, make_x,
                         forward, barycenter, align_all)
from origin.gen import cond_vec, train_generator

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--reg-steps", type=int, default=3000)
ap.add_argument("--diff-steps", type=int, default=10000)
ap.add_argument("--samples", type=int, default=10)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--kinds", default="reg,diff")
ap.add_argument("--arms", default="")
args = ap.parse_args()
if args.quick:
    args.seeds, args.reg_steps, args.diff_steps, args.samples = 2, 300, 600, 4

dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("results", exist_ok=True)
LOG = open("results/log.txt", "a")
def log(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

TRAIN_A = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
VAL_A, TEST_A, EXTRAP_A = [0.1, 0.7], [0.3, 0.5, 0.9], [1.2]
EVAL_A = VAL_A + TEST_A + EXTRAP_A
x_val, x_test = make_x(4096, SEED_VAL, dev), make_x(4096, SEED_TEST, dev)
log(f"\n=== run {time.ctime()} device={dev} {torch.cuda.get_device_name(0) if dev == 'cuda' else platform.processor()} "
    f"torch={torch.__version__} args={vars(args)}")

# ------------------------------------------------------------------ Stage 1: zoo
zoo_path = "results/zoo.pt"
if os.path.exists(zoo_path):
    Z = torch.load(zoo_path, map_location=dev)
    log("loaded cached zoo")
else:
    rng = np.random.default_rng(0)
    spec = []  # (group, family, p)
    spec += [("target", "target", a) for a in TRAIN_A for _ in range(8)]
    spec += [("extra", "target", a) for a in TRAIN_A for _ in range(16)]           # arm D
    spec += [("ref", "target", a) for a in EVAL_A for _ in range(8)]               # reference only
    spec += [("aux", f, float(p)) for f in FAMILIES[1:] for p in rng.uniform(0, 1, 24)]
    t0 = time.time(); torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
    W = train_nets([s[1] for s in spec], [s[2] for s in spec], seed=12345, device=dev)
    zoo_time = time.time() - t0
    Z = dict(W=W, group=[s[0] for s in spec], fam=[s[1] for s in spec], p=[s[2] for s in spec],
             rand=init_params(96, 777, dev), zoo_time=zoo_time,
             zoo_peak_mb=torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None)
    torch.save(Z, zoo_path)
    log(f"zoo: {len(spec)} nets trained in {zoo_time:.1f}s (one batched run, 100 epochs each)")

def sel(g):
    i = [k for k, v in enumerate(Z["group"]) if v == g]
    return Z["W"][i], [Z["fam"][k] for k in i], [Z["p"][k] for k in i]

Wt, ft, pt = sel("target"); We, fe, pe = sel("extra"); Wr, fr, pr = sel("ref"); Wa, fa, pa = sel("aux")
# lineage check: every net is one independent init (distinct init seeds via one RNG stream); groups disjoint
assert len({tuple(w[:8].tolist()) for w in Z["W"]}) == len(Z["W"]), "duplicate checkpoints"

# source quality (reported, not filtered)
def q_by_cond(W, ps, x):
    return {a: float(np.mean([nmse(W[i:i + 1], "target", a, x).item() for i in range(len(ps)) if ps[i] == a]))
            for a in sorted(set(ps))}
log("target zoo test-NMSE by cond:", {k: round(v, 4) for k, v in q_by_cond(Wt, pt, x_test).items()})
ref_q = {a: nmse(Wr[[i for i in range(len(pr)) if pr[i] == a]], "target", a, x_test).numpy() for a in EVAL_A}
log("reference (conventional) test-NMSE:", {a: round(float(v.mean()), 4) for a, v in ref_q.items()})
aux_q = {f: float(np.mean([nmse(Wa[i:i + 1], f, pa[i], x_test).item() for i in range(len(fa)) if fa[i] == f]))
         for f in FAMILIES[1:]}
log("aux zoo test-NMSE by family:", {k: round(v, 4) for k, v in aux_q.items()})

# ------------------------------------------------------------------ alignment + standardization (training only)
t0 = time.time()
ref = barycenter(Wt)
def shuffle_tensors(W, seed=555):
    g = torch.Generator().manual_seed(seed); out = W.clone(); i = 0
    for _, shp in __import__("origin.core", fromlist=["SHAPES"]).SHAPES:
        n = int(np.prod(shp))
        for m in range(len(out)):
            out[m, i:i + n] = out[m, i:i + n][torch.randperm(n, generator=g).to(W.device)]
        i += n
    return out
At, Ae, Aa, Ar, As = (align_all(ref, W) for W in (Wt, We, Wa, Z["rand"], shuffle_tensors(Wa)))
log(f"alignment: {time.time() - t0:.1f}s")
mu, sd = At.mean(0), At.std(0).clamp_min(1e-3)
std = lambda w: (w - mu) / sd
unstd = lambda z: z * sd + mu
fid = lambda fams: [FAMILIES.index(f) for f in fams]
tz, tc = std(At), cond_vec(fid(ft), pt, dev)
arms = {
    "A1": (tz, tc, 0.0),                                        # aux slots masked
    "A2": (tz, tc, 1.0),                                        # aux slots = target replay
    "B": (std(Aa), cond_vec(fid(fa), pa, dev), 1.0),            # real heterogeneous aux
    "B_tl": (std(Aa[[i for i, f in enumerate(fa) if f == "aux_targetlike"]]),
             cond_vec([1] * 24, [p for f, p in zip(fa, pa) if f == "aux_targetlike"], dev), 1.0),
    "C": (std(Ar), cond_vec(fid(fa), pa, dev), 1.0),            # untrained weights, same descriptors as B
    "C_shuf": (std(As), cond_vec(fid(fa), pa, dev), 1.0),       # real aux, entries shuffled within each tensor
    "D": (std(Ae), cond_vec(fid(fe), pe, dev), 1.0),            # more independent target nets
}

rows = []
def record(method, arm, kind, seed, a, vals, extra=None):
    for k, v in enumerate(np.atleast_1d(vals)):
        rows.append(dict(method=method, arm=arm, kind=kind, seed=seed, a=a, sample=k, nmse=float(v), **(extra or {})))

def eval_w(w, a):
    x = x_test if a not in VAL_A else x_val
    out = forward(w, x)
    assert torch.isfinite(out).all(), "non-finite output"
    return nmse(w, "target", a, x).numpy()

# ------------------------------------------------------------------ simple baselines (target zoo only)
def nb(a):  # nearest training condition(s) by descriptor only; ties kept
    d = min(abs(b - a) for b in TRAIN_A)
    return [b for b in TRAIN_A if abs(abs(b - a) - d) < 1e-9]
def by(A, ps, b): return A[[i for i in range(len(ps)) if ps[i] == b]]
for a in EVAL_A:
    record("random_init", "-", "-", 0, a, eval_w(init_params(16, 4242, dev), a))
    record("ref_conventional", "-", "-", 0, a, eval_w(by(Wr, pr, a), a))
    near = nb(a)
    record("nearest_source", "-", "-", 0, a, eval_w(torch.cat([by(Wt, pt, b) for b in near]), a))
    if len(near) == 2:
        lo, hi = near; t = (a - lo) / (hi - lo)
        record("aligned_interp_pairs", "-", "-", 0, a, eval_w((1 - t) * by(At, pt, lo) + t * by(At, pt, hi), a))
        soup = (1 - t) * by(At, pt, lo).mean(0) + t * by(At, pt, hi).mean(0)
        record("aligned_soup_interp", "-", "-", 0, a, eval_w(soup[None], a))
        ens = (1 - t) * forward(by(Wt, pt, lo), x_test) + t * forward(by(Wt, pt, hi), x_test)  # NOT a single model
        y = task_fn("target", a, x_test)
        record("output_ensemble_interp(not single model)", "-", "-", 0, a,
               (((ens - y) ** 2).mean(1) / y.var()).cpu().numpy())
    else:  # extrapolation: linear weight extrapolation from last two conditions
        t = (a - 0.8) / 0.2
        record("aligned_interp_pairs", "-", "-", 0, a, eval_w((1 - t) * by(At, pt, 0.8) + t * by(At, pt, 1.0), a))
# conditional linear-Gaussian in weight space: z = U + V*phi(a) + PCA-Gaussian residual (target zoo only)
phi = lambda a: torch.tensor([[1.0, a, a * a]], device=dev)
Phi = torch.cat([phi(a) for a in pt])
coef = torch.linalg.lstsq(Phi, tz).solution
res = tz - Phi @ coef
Ures, Sres, Vres = torch.linalg.svd(res, full_matrices=False)
k = 16; Lk = Sres[:k] / np.sqrt(len(res) - 1)
g0 = torch.Generator(device=dev).manual_seed(0)
for a in EVAL_A:
    m = phi(a) @ coef
    record("cond_gauss_mean", "-", "-", 0, a, eval_w(unstd(m), a))
    zs = m + (torch.randn(args.samples, k, device=dev, generator=g0) * Lk) @ Vres[:k]
    record("cond_gauss_pca_sample", "-", "-", 0, a, eval_w(unstd(zs), a))
# nearest + noise, sigma tuned on validation conditions only
best = None
for s in [0.01, 0.03, 0.1, 0.3]:
    v = np.mean([eval_w(unstd(std(by(At, pt, nb(a)[0])) + s * torch.randn(8, NPARAM, device=dev, generator=g0)), a).mean() for a in VAL_A])
    best = (v, s) if best is None or v < best[0] else best
log(f"noise baseline: sigma={best[1]} (val NMSE {best[0]:.4f})")
for a in EVAL_A:
    base = torch.cat([std(by(At, pt, b)) for b in nb(a)])
    record("nearest_plus_noise", "-", "-", 0, a, eval_w(unstd(base + best[1] * torch.randn_like(base)), a))

# ------------------------------------------------------------------ Stage 2: matched generator arms
gen_meta = {}
novelty = []
tz_nn = torch.cdist(tz, tz).fill_diagonal_(float("inf")).min(1).values.median().item()  # seed-to-seed scale
def save():
    with open("results/metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    json.dump(dict(args=vars(args), device=dev, torch=torch.__version__, zoo_time_s=Z["zoo_time"],
                   zoo_peak_mb=Z["zoo_peak_mb"], gen_meta=gen_meta, novelty=novelty, noise_sigma=best[1],
                   seed_to_seed_nn_dist=tz_nn, aux_quality=aux_q, n_param=NPARAM),
              open("results/results.json", "w"), indent=1)
save()
for kind, steps in [(k, {"reg": args.reg_steps, "diff": args.diff_steps, "diffx0": args.diff_steps}[k]) for k in args.kinds.split(",")]:
    for arm, (az, ac, w_aux) in [(k, v) for k, v in arms.items() if not args.arms or k in args.arms.split(",")]:
        for seed in range(args.seeds):
            if dev == "cuda": torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            G = train_generator(kind, tz, tc, az, ac, w_aux, steps, seed, dev)
            if dev == "cuda": torch.cuda.synchronize()
            tt = time.time() - t0
            n = 1 if kind == "reg" else args.samples
            gen = torch.Generator(device=dev).manual_seed(1000 + seed)
            for a in EVAL_A:
                t1 = time.time()
                z = G.sample(cond_vec([0] * n, [a] * n, dev), gen)
                lat = (time.time() - t1) / n
                w = unstd(z)
                dn = (torch.cdist(z, tz).min(1).values / tz_nn).cpu().numpy()
                record(f"gen_{kind}", arm, kind, seed, a, eval_w(w, a), None)
                for k_, d in enumerate(dn):
                    novelty.append(dict(kind=kind, arm=arm, seed=seed, a=a, sample=k_, nn_dist_ratio=float(d)))
            gen_meta[f"{kind}/{arm}/{seed}"] = dict(train_s=tt, gen_s_per_sample=lat, params=G.nparams(),
                                                   peak_alloc_mb=torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None,
                                                   peak_reserved_mb=torch.cuda.max_memory_reserved() / 2**20 if dev == "cuda" else None)
            save()
            log(f"{kind:4s} {arm:5s} seed{seed} train {tt:6.1f}s  test-NMSE "
                + " ".join(f"{r['a']}:{r['nmse']:.3f}" for r in rows[-len(EVAL_A) * n::n]))
    # H3 proxy: same regression generator on UNALIGNED (naive flatten) weights, arm A2
    if kind == "reg":
        mu_u, sd_u = Wt.mean(0), Wt.std(0).clamp_min(1e-3)
        for seed in range(args.seeds):
            G = train_generator("reg", (Wt - mu_u) / sd_u, tc, (Wt - mu_u) / sd_u, tc, 1.0, steps, seed, dev)
            for a in EVAL_A:
                record("gen_reg_unaligned", "A2", "reg", seed, a, eval_w(G.sample(cond_vec([0], [a], dev)) * sd_u + mu_u, a))

save()
log("done.")
