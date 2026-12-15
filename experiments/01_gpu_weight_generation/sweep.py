"""ORIGIN-Zoo scaling sweep: is data quantity/quality/relatedness the bottleneck?

Same mixture benchmark and generators as run.py; only the zoo changes.
Sizes n = 8, 32, 128 independent nets per training condition (48 / 192 / 768 target nets).
Arms per size:
  T      target only (aux slots replay target, = A2)
  T_q    target, quality-filtered: drop worst 25% per condition by TRAINING-stream NMSE (no test data)
  T+R    target + 6n related nets (aux_targetlike family, same functional form on other inputs)
Kill rule (fixed before running): if the best generator's gap to nearest-checkpoint retrieval does not
shrink as n grows, data quantity is not the bottleneck for this generator class.
Usage: python sweep.py [--seeds 3]
"""
import argparse, csv, json, os, time
import numpy as np
import torch
from origin.core import (SEED_TEST, SEED_TRAIN, train_nets, nmse, make_x, forward, barycenter, align_all, init_params)
from origin.gen import cond_vec, train_generator

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--sizes", default="8,32,128")
ap.add_argument("--reg-steps", type=int, default=3000)
ap.add_argument("--diff-steps", type=int, default=10000)
ap.add_argument("--samples", type=int, default=10)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "results_sweep"; os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
log(f"\n=== sweep {time.ctime()} {dev} args={vars(args)}")

TRAIN_A, TEST_A = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], [0.3, 0.5, 0.9]
NMAX = max(int(s) for s in args.sizes.split(","))
x_tr, x_te = make_x(2048, SEED_TRAIN, dev), make_x(4096, SEED_TEST, dev)

zp = f"{OUT}/zoo.pt"
if os.path.exists(zp):
    Z = torch.load(zp, map_location=dev)
else:
    t0 = time.time()
    rng = np.random.default_rng(7)
    tp = [a for _ in range(NMAX) for a in TRAIN_A]                      # index k*6+j: replicate k, condition j
    rp = rng.uniform(0, 1, 6 * NMAX).tolist()
    W = train_nets(["target"] * len(tp) + ["aux_targetlike"] * len(rp), tp + rp, seed=424242, device=dev)
    Z = dict(Wt=W[:len(tp)], pt=tp, Wr=W[len(tp):], pr=rp, time=time.time() - t0)
    torch.save(Z, zp)
log(f"zoo: {len(Z['pt'])} target + {len(Z['pr'])} related nets, trained in {Z['time']:.1f}s")
# training-stream quality (allowed for filtering: no test data)
qtr = torch.cat([nmse(Z["Wt"][i:i + 1], "target", Z["pt"][i], x_tr) for i in range(len(Z["pt"]))]).numpy()
log(f"training-stream NMSE: median {np.median(qtr):.4f}, 90th pct {np.percentile(qtr, 90):.4f}, max {qtr.max():.4f}")

rows, novelty, meta = [], [], {}
def save():
    with open(f"{OUT}/metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(args=vars(args), novelty=novelty, meta=meta, zoo_time=Z["time"]), open(f"{OUT}/results.json", "w"), indent=1)
def rec(method, n, arm, seed, a, w):
    v = nmse(w, "target", a, x_te).numpy()
    assert np.isfinite(forward(w, x_te).cpu().numpy()).all()
    for k, x in enumerate(v): rows.append(dict(method=method, n=n, arm=arm, seed=seed, a=a, sample=k, nmse=float(x)))

for n in [int(s) for s in args.sizes.split(",")]:
    idx = list(range(6 * n))
    Wt, pt = Z["Wt"][idx], [Z["pt"][i] for i in idx]
    keep = [i for i in idx if qtr[i] <= np.percentile([qtr[j] for j in idx if Z["pt"][j] == Z["pt"][i]], 75)]
    Wr, pr = Z["Wr"][:6 * n], Z["pr"][:6 * n]
    t0 = time.time()
    ref = barycenter(Wt)
    At, Ar = align_all(ref, Wt), align_all(ref, Wr)
    log(f"n={n}: aligned {len(Wt)}+{len(Wr)} nets in {time.time() - t0:.1f}s; quality filter keeps {len(keep)}/{len(idx)}")
    mu, sd = At.mean(0), At.std(0).clamp_min(1e-3)
    std = lambda w: (w - mu) / sd; unstd = lambda z: z * sd + mu
    tz, tc = std(At), cond_vec([0] * len(pt), pt, dev)
    tq, cq = tz[keep], tc[keep]
    arms = {"T": (tz, tc, tz, tc), "T_q": (tq, cq, tq, cq), "T+R": (tz, tc, std(Ar), cond_vec([1] * len(pr), pr, dev))}
    # baselines from the same zoo
    by = lambda A, b: A[[i for i in range(len(pt)) if pt[i] == b]]
    for a in TEST_A:
        lo, hi = a - 0.1, a + 0.1
        lo, hi = min(TRAIN_A, key=lambda b: abs(b - lo)), min(TRAIN_A, key=lambda b: abs(b - hi))
        rec("nearest_source", n, "-", 0, a, torch.cat([by(Wt, lo), by(Wt, hi)]))
        rec("aligned_soup_interp", n, "-", 0, a, unstd(std(0.5 * by(At, lo).mean(0) + 0.5 * by(At, hi).mean(0)))[None])
        rec("ref_random", n, "-", 0, a, init_params(8, 4242, dev))
    nn_scale = torch.cdist(tz, tz).fill_diagonal_(float("inf")).min(1).values.median().item()
    for kind, steps in [("reg", args.reg_steps), ("diffx0", args.diff_steps)]:
        for arm, (z1, c1, z2, c2) in arms.items():
            for seed in range(args.seeds):
                t0 = time.time()
                G = train_generator(kind, z1, c1, z2, c2, 1.0, steps, seed, dev)
                tt = time.time() - t0
                m = 1 if kind == "reg" else args.samples
                gen = torch.Generator(device=dev).manual_seed(1000 + seed)
                for a in TEST_A:
                    z = G.sample(cond_vec([0] * m, [a] * m, dev), gen)
                    rec(f"gen_{kind}", n, arm, seed, a, unstd(z))
                    novelty += [dict(n=n, kind=kind, arm=arm, seed=seed, a=a, ratio=float(r))
                                for r in (torch.cdist(z, tz).min(1).values / nn_scale).cpu().numpy()]
                meta[f"{n}/{kind}/{arm}/{seed}"] = dict(train_s=tt)
                save()
                log(f"n={n:3d} {kind:6s} {arm:4s} seed{seed} {tt:5.1f}s  " + " ".join(f"{r['a']}:{r['nmse']:.3f}" for r in rows[-3 * m::m]))
log("done.")
