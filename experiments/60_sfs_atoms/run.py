"""Exp 60: SFS atom suite (synthetic 1-D functions). Usage: python run.py SEED [SEED ...]

Five sub-experiments per seed (see README for gates):
  A in_family   targets from the source grammar, new parameters
  B held_family targets from primitive families never in the source library
  C compose     products, max and nesting of source primitives (+ atom algebra)
  D neuron      complete 1-hidden-layer tanh networks built from source-network neurons (all of A-C rows)
  E scale/mdl   dictionary size, library size, and smallest network reaching NMSE 0.1
Env: ORIGIN_OUTPUT_SUFFIX, ORIGIN_QUICK=1 (tiny smoke run).
"""
import csv, os, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.decomposition import DictionaryLearning, PCA
from sklearn.linear_model import OrthogonalMatchingPursuit

QUICK = os.environ.get("ORIGIN_QUICK") == "1"
HERE = Path(__file__).resolve().parent
OUT = HERE / f"results{os.environ.get('ORIGIN_OUTPUT_SUFFIX', '')}.csv"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
G = np.linspace(-1, 1, 401)
NS = [8, 16, 32, 64]
S_SRC, S_VAL, T_PER = (180, 30, 8) if not QUICK else (40, 8, 2)
STEPS = 2000 if not QUICK else 100
FIELDS = ["seed", "task", "kind", "target", "n", "method", "nmse", "params", "hp"]


def nz(y):
    return (y - y.mean()) / (y.std() + 1e-8)


# ---------------------------------------------------------------- function families
def p_src(r, x):
    k = r.integers(4)
    if k == 0: return np.sin(r.uniform(1, 4) * np.pi * x + r.uniform(-np.pi, np.pi))
    if k == 1: return np.tanh(r.uniform(.8, 4) * (x - r.uniform(-.7, .7)))
    if k == 2: return np.exp(-.5 * ((x - r.uniform(-.8, .8)) / r.uniform(.12, .5)) ** 2)
    return np.abs(x - r.uniform(-.8, .8))


def p_held(r, x):   # families absent from the source grammar
    k = r.integers(4)
    if k == 0: return np.polynomial.legendre.legval(x, r.normal(size=8) * (np.arange(8) >= 3))
    if k == 1: f = r.uniform(1.5, 4); return ((f * x + r.uniform()) % 1.0) - .5          # sawtooth
    if k == 2: return np.sin(r.uniform(2, 6) * x ** 2 * np.pi + r.uniform(-3, 3) * x)    # chirp
    c, w = r.uniform(-.6, .6), r.uniform(.1, .35)                                         # flat-top pulse
    return 1 / (1 + np.exp(-40 * (x - c + w))) - 1 / (1 + np.exp(-40 * (x - c - w)))


def summed(r, prim):
    return nz(sum(r.normal() * nz(prim(r, G)) for _ in range(4)))


def composed(r):
    op = ["product", "max", "nest"][r.integers(3)]
    a, b = nz(p_src(r, G)), nz(p_src(r, G))
    if op == "product": y = a * b + .5 * nz(p_src(r, G))
    elif op == "max": y = np.maximum(a, b)
    else: y = p_src(r, np.tanh(.6 * a))
    return op, nz(y)


def nmse(t, p):
    return float(np.mean((t - p) ** 2) / (np.var(t) + 1e-12))


# ---------------------------------------------------------------- linear fitters (closed form, LOO where tuned on target)
def ridge_fit(A, y, alpha):
    """A: [n,k] design, centred intercept. Returns coef, mean."""
    m = y.mean(); Ac = A - A.mean(0)
    c = np.linalg.solve(Ac.T @ Ac + alpha * np.eye(A.shape[1]), Ac.T @ (y - m))
    return c, m - A.mean(0) @ c


def basis_pred(B, ix, obs, k, alpha):
    A = B[:k].T
    c, b0 = ridge_fit(A[ix], obs, alpha)
    return A @ c + b0


def krr_pred(ix, obs, gamma, alpha, loo=False):
    x = G[ix]; m = obs.mean()
    K = np.exp(-gamma * (x[:, None] - x[None]) ** 2)
    Kinv = np.linalg.inv(K + alpha * np.eye(len(x)))
    a = Kinv @ (obs - m)
    if loo:
        return float(np.mean((a / np.diag(Kinv)) ** 2))
    return np.exp(-gamma * (G[:, None] - x[None]) ** 2) @ a + m


def poly_pred(ix, obs, deg, loo=False):
    A = np.polynomial.legendre.legvander(G, deg)[:, 1:]
    Ai = A[ix] - A[ix].mean(0); y = obs - obs.mean()
    H = Ai @ np.linalg.solve(Ai.T @ Ai + 1e-3 * np.eye(deg), Ai.T)
    if loo:
        return float(np.mean(((y - H @ y) / (1 - np.diag(H) + 1e-9)) ** 2))
    c, b0 = ridge_fit(A[ix], obs, 1e-3)
    return A @ c + b0


def omp_pred(D, ix, obs, k):
    """D: [m,G] atoms (unit norm rows). OMP picks k atoms on target obs, then least squares."""
    k = min(k, len(ix) - 1, D.shape[0])
    o = OrthogonalMatchingPursuit(n_nonzero_coefs=k, fit_intercept=True).fit(D[:, ix].T, obs)
    return D.T @ o.coef_ + o.intercept_, int(np.count_nonzero(o.coef_))


# ---------------------------------------------------------------- batched tanh MLPs (torch)
def mlp_init(B, widths, gen):
    Ws, bs = [], []
    for a, b in zip(widths[:-1], widths[1:]):
        Ws.append((torch.randn(B, a, b, generator=gen) * (1.5 / a ** .5)).to(DEV).requires_grad_())
        bs.append((torch.randn(B, 1, b, generator=gen) * .5).to(DEV).requires_grad_())
    return Ws, bs


def mlp_fwd(Ws, bs, x, upto=None):
    h = x
    for i, (W, b) in enumerate(zip(Ws, bs)):
        if upto is not None and i == upto:
            return h
        h = torch.bmm(h, W) + b
        if i < len(Ws) - 1:
            h = torch.tanh(h)
    return h


def mlp_train(Ws, bs, X, Y, steps, lr, wd=0.0, params=None):
    """X,Y: [B,n,1]/[B,n,o] tensors. Trains all B nets at once (sum of per-net mean losses)."""
    opt = torch.optim.Adam(params or (Ws + bs), lr=lr, weight_decay=wd)
    for _ in range(steps):
        loss = ((mlp_fwd(Ws, bs, X) - Y) ** 2).mean(dim=(1, 2)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return Ws, bs


def tens(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)


# ---------------------------------------------------------------- per-seed setup
def setup(seed, S=S_SRC, light=False):
    r = np.random.default_rng([60, seed])
    src = np.array([summed(r, p_src) for _ in range(S)])
    val = np.array([summed(r, p_src) for _ in range(S_VAL)])
    gen = torch.Generator().manual_seed(seed)
    atoms = {}
    atoms["pca"] = PCA(n_components=min(64, S - 1)).fit(src).components_
    rr = np.random.default_rng([61, seed])        # random smooth atoms: GP samples, lengthscale 0.15
    Kg = np.exp(-(G[:, None] - G[None]) ** 2 / (2 * .15 ** 2)) + 1e-6 * np.eye(len(G))
    atoms["random"] = nz((np.linalg.cholesky(Kg) @ rr.normal(size=(len(G), 64))).T)
    if light:   # library-size sweep only needs PCA and random atoms
        return dict(src=src, val=val, atoms=atoms)
    dl = DictionaryLearning(n_components=48 if not QUICK else 12, alpha=.5, max_iter=60, random_state=seed).fit(src)
    atoms["dict"] = dl.components_ / (np.linalg.norm(dl.components_, axis=1, keepdims=True) + 1e-9)
    # neuron atoms: train one 1->16->1 tanh net per source function, keep every hidden unit
    Ws, bs = mlp_init(S, [1, 16, 1], gen)
    mlp_train(Ws, bs, tens(G)[None, :, None].expand(S, -1, -1), tens(src)[:, :, None], STEPS, 1e-2)
    w = Ws[0].detach().cpu().numpy().reshape(-1); b = bs[0].detach().cpu().numpy().reshape(-1)
    def neurons(w, b):
        H = np.tanh(np.outer(w, G) + b[:, None]); H = H[H.std(1) > 1e-3]
        return (H - H.mean(1, keepdims=True)) / (np.linalg.norm(H - H.mean(1, keepdims=True), axis=1, keepdims=True) + 1e-9)
    atoms["neuron"] = neurons(w, b)
    atoms["neuron_shuffled"] = neurons(rr.permutation(w), rr.permutation(b))   # same weight marginals, pairing broken
    # multitask backbone: 1->64->64->S on all source functions (conventional transfer baseline)
    Wm, bm = mlp_init(1, [1, 64, 64, S], gen)
    mlp_train(Wm, bm, tens(G)[None, :, None], tens(src.T)[None], STEPS * 2, 3e-3)
    feat = mlp_fwd(Wm, bm, tens(G)[None, :, None], upto=2)[0].detach().cpu().numpy().T   # [64,G]
    atoms["mt_feat"] = feat
    return dict(src=src, val=val, atoms=atoms, backbone=(Wm, bm), gen=gen, r=np.random.default_rng([62, seed]))


def obs_idx(r, n):
    return np.sort(r.choice(len(G), n, replace=False))


def tune(env, n, cands, predict):
    """Pick hyperparameter with lowest median NMSE on validation source functions (no target information)."""
    r = np.random.default_rng([63, n])
    trials = [(v, obs_idx(r, n)) for v in env["val"]]
    trials = [(v, ix, v[ix] + r.normal(0, .02, n)) for v, ix in trials]
    return min(cands, key=lambda h: np.median([nmse(v, predict(ix, o, h)) for v, ix, o in trials]))


# ---------------------------------------------------------------- methods
def linear_methods(env, n, compose_algebra):
    A = env["atoms"]; tuned = {}
    ks = [k for k in (4, 8, 16, 32) if k < n] or [n - 1]
    ab = [(k, a) for k in ks for a in (1e-4, 1e-2, 1.0)]
    for name in ("pca", "random", "mt_feat"):
        f = (lambda B: lambda ix, o, h: basis_pred(B, ix, o, *h))(A[name])
        tuned[name] = (f, tune(env, n, ab if name != "mt_feat" else [(64, a) for a in (1e-4, 1e-2, 1.0, 10.0)], f))
    for name in ("dict", "neuron", "neuron_shuffled"):
        f = (lambda D: lambda ix, o, h: omp_pred(D, ix, o, h)[0])(A[name])
        tuned[name] = (f, tune(env, n, [k for k in (2, 4, 8, 16) if k < n], f))
    gk = [(g, a) for g in (1, 4, 16, 64) for a in (1e-3, 1e-2, 1e-1)]
    f = lambda ix, o, h: krr_pred(ix, o, *h)
    tuned["rbf_src"] = (f, tune(env, n, gk, f))
    if compose_algebra:   # atom algebra: top-8 PCA atoms plus all pairwise products
        P = A["pca"][:8]; Q = np.vstack([P] + [P[i] * P[j] for i in range(8) for j in range(i, 8)])
        Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
        f = lambda ix, o, h: omp_pred(Q, ix, o, h)[0]
        tuned["atom_algebra"] = (f, tune(env, n, [k for k in (2, 4, 8, 16) if k < n], f))
    return tuned


def mlp_methods(env, targets, n, seed):
    """scratch 1->16->1 and fine-tuned multitask backbone, batched over targets. Returns {name: [preds]}."""
    r = np.random.default_rng([64, seed, n]); T = len(targets)
    ixs = [obs_idx(r, n) for _ in targets]
    obs = [t[ix] + r.normal(0, .02, n) for t, ix in zip(targets, ixs)]
    X = tens(np.stack([G[ix] for ix in ixs]))[:, :, None]; Y = tens(np.stack(obs))[:, :, None]
    gen = torch.Generator().manual_seed(seed * 100 + n)
    Ws, bs = mlp_init(T, [1, 16, 1], gen)
    mlp_train(Ws, bs, X, Y, STEPS, 1e-2, 1e-4)
    Gx = tens(G)[None, :, None].expand(T, -1, -1)
    out = {"mlp_scratch": mlp_fwd(Ws, bs, Gx)[:, :, 0].detach().cpu().numpy()}
    Wm, bm = env["backbone"]
    W = [w.detach().repeat(T, 1, 1).requires_grad_() for w in Wm[:2]]
    B = [b.detach().repeat(T, 1, 1).requires_grad_() for b in bm[:2]]
    F = env["atoms"]["mt_feat"]
    heads = [ridge_fit(F.T[ix], o, 1e-2) for ix, o in zip(ixs, obs)]
    W.append(tens(np.stack([c for c, _ in heads]))[:, :, None].requires_grad_())
    B.append(tens(np.array([b0 for _, b0 in heads]))[:, None, None].requires_grad_())
    mlp_train(W, B, X, Y, STEPS // 5, 1e-3, 1e-4)
    out["mt_finetune"] = mlp_fwd(W, B, Gx)[:, :, 0].detach().cpu().numpy()
    return out, ixs, obs


def run_seed(seed):
    t0 = time.time(); env = setup(seed); rows = []
    r = np.random.default_rng([65, seed])
    tasks = [("A_in_family", "sum_src", summed(r, p_src)) for _ in range(T_PER)]
    tasks += [("B_held_family", "sum_held", summed(r, p_held)) for _ in range(T_PER)]
    tasks += [("C_compose",) + composed(r) for _ in range(T_PER)]
    targets = [t for _, _, t in tasks]

    def add(i, n, method, p, params="", hp=""):
        task, kind, _ = tasks[i]
        rows.append(dict(seed=seed, task=task, kind=kind, target=i, n=n, method=method, nmse=round(nmse(targets[i], p), 6), params=params, hp=hp))

    for n in NS:
        tuned = linear_methods(env, n, compose_algebra=True)
        mlp, ixs, obs = mlp_methods(env, targets, n, seed)
        for i, (ix, o) in enumerate(zip(ixs, obs)):
            add(i, n, "rbf_loo", krr_pred(ix, o, *min([(g, a) for g in (1, 4, 16, 64) for a in (1e-3, 1e-2, 1e-1)], key=lambda h: krr_pred(ix, o, *h, loo=True))))
            add(i, n, "poly_loo", poly_pred(ix, o, min([d for d in (3, 5, 7, 9) if d < n - 1] or [2], key=lambda d: poly_pred(ix, o, d, loo=True))))
            for name, (f, h) in tuned.items():
                prm = (3 * h + 1) if name.startswith("neuron") else ""
                add(i, n, name, f(ix, o, h), prm, str(h))
            add(i, n, "mlp_scratch", mlp["mlp_scratch"][i], 49)
            add(i, n, "mt_finetune", mlp["mt_finetune"][i])

    # E1: dictionary size and library size (n = 32, in- and held-family targets)
    r2 = np.random.default_rng([66, seed]); n = 32
    sc = [(k, summed(r2, p_src)) for k in range(T_PER)] + [(k, summed(r2, p_held)) for k in range(T_PER)]
    sc_ix = [obs_idx(r2, n) for _ in sc]; sc_o = [t[ix] + r2.normal(0, .02, n) for (_, t), ix in zip(sc, sc_ix)]
    for S in (20, 60, 180, 540) if not QUICK else (20,):
        e = setup(seed, S, light=True) if S != S_SRC else env
        for K in (4, 8, 16, 24):
            if K > len(e["atoms"]["pca"]):
                continue
            for name in ("pca", "random"):
                B = e["atoms"][name]; f = lambda ix, o, a: basis_pred(B, ix, o, K, a)
                a = tune(e, n, (1e-4, 1e-2, 1.0), f)
                for j, ((_, t), ix, o) in enumerate(zip(sc, sc_ix, sc_o)):
                    rows.append(dict(seed=seed, task="E_scale", kind="in" if j < T_PER else "held", target=j, n=n,
                                     method=f"{name}_S{S}_K{K}", nmse=round(nmse(t, f(ix, o, a)), 6), params=K, hp=a))
    # E2: smallest 1-hidden-layer tanh net reaching NMSE <= 0.1 from 64 observations:
    #     neuron atoms (k copied hidden units + fitted output) vs scratch training at width k
    n = 64; R = 6   # scratch: 6 restarts per target, keep best on observations
    obs64 = []
    for j, (_, t) in enumerate(sc):
        ix = obs_idx(r2, n); o = t[ix] + r2.normal(0, .02, n); obs64.append((ix, o))
        for k in (1, 2, 4, 8, 16, 32):
            p, used = omp_pred(env["atoms"]["neuron"], ix, o, k)
            rows.append(dict(seed=seed, task="E_mdl", kind="in" if j < T_PER else "held", target=j, n=n, method=f"neuron_k{k}",
                             nmse=round(nmse(t, p), 6), params=3 * used + 1, hp=k))
    X = tens(np.repeat(np.stack([G[ix] for ix, _ in obs64]), R, 0))[:, :, None]
    Y = tens(np.repeat(np.stack([o for _, o in obs64]), R, 0))[:, :, None]
    Gx = tens(G)[None, :, None].expand(len(X), -1, -1)
    for k in (1, 2, 4, 8, 16, 32):
        Ws, bs = mlp_init(len(X), [1, k, 1], torch.Generator().manual_seed(seed * 1000 + k))
        mlp_train(Ws, bs, X, Y, STEPS, 1e-2)
        P = mlp_fwd(Ws, bs, Gx)[:, :, 0].detach().cpu().numpy()
        for j, ((_, t), (ix, o)) in enumerate(zip(sc, obs64)):
            best = min(range(j * R, j * R + R), key=lambda q: np.mean((P[q][ix] - o) ** 2))
            rows.append(dict(seed=seed, task="E_mdl", kind="in" if j < T_PER else "held", target=j, n=n, method=f"scratch_w{k}",
                             nmse=round(nmse(t, P[best]), 6), params=3 * k + 1, hp=k))
    print(f"seed {seed}: {len(rows)} rows {time.time() - t0:.0f}s", flush=True)
    return rows


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0]
    done = {int(r["seed"]) for r in csv.DictReader(open(OUT))} if OUT.is_file() else set()
    for s in seeds:
        if s in done:
            continue
        rows = run_seed(s)
        new = not OUT.is_file()
        with open(OUT, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
