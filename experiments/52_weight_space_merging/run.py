"""Exp 52: weight-space merging vs function-space composition. CPU only."""
import os, sys, json, csv, time, itertools
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "09_donor_compiler"))
from source import truths, uniform, DIM  # exp 09 generator, 12 sources

K, W = 12, 64
SEEDS = (101, 202, 303)
NTASK = 8


def init_params(g, members):
    ps = []
    for i, o in ((DIM, W), (W, W), (W, 1)):
        b = i ** -0.5
        ps.append((torch.empty(members, i, o).uniform_(-b, b, generator=g),
                   torch.empty(members, 1, o).uniform_(-b, b, generator=g)))
    return [t for pair in ps for t in pair]  # W0,B0,W1,B1,W2,B2


def fwd(p, x):  # p tensors with leading member dim; x [M,n,8]
    h = F.gelu(torch.bmm(x, p[0]) + p[1], approximate="tanh")
    h = F.gelu(torch.bmm(h, p[2]) + p[3], approximate="tanh")
    return (torch.bmm(h, p[4]) + p[5]).squeeze(-1)


def fit(p, x, y, steps, lr, wd=0.0, batch=256, rng=None):
    p = [t.clone().requires_grad_(True) for t in p]
    opt = torch.optim.AdamW(p, lr=lr, weight_decay=wd)
    M = p[0].shape[0]
    for s in range(steps):
        if batch is None:
            xb, yb = x, y
        else:
            ids = torch.from_numpy(rng.integers(x.shape[1], size=batch))
            xb, yb = x[:, ids], y[:, ids]
        opt.zero_grad()
        ((fwd(p, xb) - yb) ** 2).mean().backward()
        opt.step()
    return [t.detach() for t in p]


def nmse(pred, y):
    return float(((pred - y) ** 2).mean() / y.var())


def run_seed(seed):
    ss = np.random.SeedSequence(seed)
    s_truth, s_unrel, s_x, s_task, s_init = [int(c.generate_state(1)[0]) for c in ss.spawn(5)]
    rng = np.random.default_rng(s_x)
    xs = uniform(rng, 16384)
    raw = truths(xs, s_truth)
    mu, sd = raw.mean(0), raw.std(0)
    zs = (raw - mu) / sd
    un = truths(xs, s_unrel); un = ((un - un.mean(0)) / un.std(0)).mean(1)
    un = (un - un.mean()) / un.std()
    X = torch.from_numpy(xs)[None]
    g = torch.Generator().manual_seed(s_init)
    p_rand = init_params(g, 1)
    p_pre = fit(p_rand, X, torch.from_numpy(un)[None].float(), 3000, 2e-3, rng=np.random.default_rng(s_init))
    bases = {}
    for name, p0, lr in (("pre", p_pre, 1e-3), ("rand", p_rand, 1e-3), ("pre_lowlr", p_pre, 1e-4)):
        p0 = [t.clone() for t in p0]
        p0[4].zero_(); p0[5].zero_()
        P0 = [t.expand(K, *t.shape[1:]).clone() for t in p0]
        PK = fit(P0, X.expand(K, -1, -1), torch.from_numpy(zs.T.copy()).float(), 1500, lr,
                 rng=np.random.default_rng(s_init + 7))
        tau = [a - b for a, b in zip(PK, P0)]
        drift = [float(((tau[0][k] ** 2).sum() + (tau[2][k] ** 2).sum()).sqrt()
                       / ((P0[0][k] ** 2).sum() + (P0[2][k] ** 2).sum()).sqrt()) for k in range(K)]
        bases[name] = dict(p0=p0, PK=PK, tau=tau, drift=drift)
    # probes
    xp = uniform(rng, 4096)
    zp = (truths(xp, s_truth) - mu) / sd
    XP = torch.from_numpy(xp)
    for name, b in bases.items():
        with torch.no_grad():
            fk = fwd(b["PK"], XP[None].expand(K, -1, -1)).T.numpy().astype(np.float64)
        b["probe_nmse"] = [float(((fk[:, k] - zp[:, k]) ** 2).mean() / zp[:, k].var()) for k in range(K)]
        b["fprobe"] = fk
    # tasks
    trng = np.random.default_rng(s_task)
    sgn = lambda n, lo, hi: trng.uniform(lo, hi, n) * trng.choice([-1, 1], n)
    tasks = []
    for fam in ("lin2", "lin3", "prod", "tanh"):
        ar = {"lin2": 2, "lin3": 3, "prod": 2, "tanh": 3}[fam]
        for t in range(NTASK):
            S = tuple(sorted(trng.choice(K, ar, replace=False).tolist()))
            if fam.startswith("lin"):
                c = sgn(ar, 0.5, 1.5); f = lambda a, c=c: a @ c
            elif fam == "prod":
                c = np.r_[sgn(2, 0.3, 0.8), sgn(1, 0.7, 1.35)]
                f = lambda a, c=c: a[:, :2] @ c[:2] + c[2] * a[:, 0] * a[:, 1]
            else:
                c = sgn(3, 0.3, 0.8); gg = trng.uniform(1, 2.5)
                f = lambda a, c=c, gg=gg: np.tanh(gg * (a @ c)) + 0.15 * (a @ c)
            x = uniform(trng, 64 + 1024)
            y = f(((truths(x, s_truth) - mu) / sd)[:, S].astype(np.float64))
            tasks.append(dict(fam=fam, t=t, S=S, f=f, x=x, y=y))
    rows = []
    sc_inputs = []
    for task in tasks:
        S, x, y = task["S"], task["x"], task["y"]
        xsup, ysup, xq, yq = x[:64], y[:64], x[64:], y[64:]
        Xt = torch.from_numpy(x)
        for name, b in bases.items():
            with torch.no_grad():
                fall = fwd(b["PK"], Xt[None].expand(K, -1, -1)).T.numpy().astype(np.float64)
            Fs = fall[:, S]
            def merged(c, bias):
                p = [b["p0"][i] + sum(float(c[j]) * b["tau"][i][S[j]:S[j]+1] for j in range(len(S))) for i in range(6)]
                with torch.no_grad():
                    return fwd(p, Xt[None])[0].numpy().astype(np.float64) + bias
            # (a) zero-shot coefficients from spec + donors on unlabeled probes
            Fp = b["fprobe"][:, S]
            A = np.c_[np.ones(len(Fp)), Fp]
            sol = np.linalg.lstsq(A, task["f"](Fp), rcond=None)[0]
            pa = merged(sol[1:], sol[0])
            rows.append(dict(seed=seed, base=name, fam=task["fam"], task=task["t"], n=0, method="ws_zs", nmse=nmse(pa[64:], yq)))
            rows.append(dict(seed=seed, base=name, fam=task["fam"], task=task["t"], n=0, method="fs_zs", nmse=nmse(task["f"](Fs[64:]), yq)))
            for n in (32, 64):
                ys = ysup[:n]
                # (c-fit) ridge on donor outputs + products
                terms = [tt for d in range(1, len(S) + 1) for tt in itertools.combinations(range(len(S)), d)]
                Phi = np.stack([Fs[:, list(tt)].prod(1) for tt in terms], 1)
                m, s = Phi[:n].mean(0), np.maximum(Phi[:n].std(0), 1e-12)
                Z = (Phi - m) / s
                beta = np.linalg.solve(Z[:n].T @ Z[:n] + 1e-3 * n * np.eye(Z.shape[1]), Z[:n].T @ (ys - ys.mean()))
                rows.append(dict(seed=seed, base=name, fam=task["fam"], task=task["t"], n=n, method="fs_fit", nmse=nmse((Z[64:] @ beta + ys.mean()), yq)))
                # (b) weight-space fit through merged net
                lin = np.linalg.lstsq(np.c_[np.ones(n), Fs[:n]], ys, rcond=None)[0]
                xs_t = torch.from_numpy(xsup[:n])[None]; ys_t = torch.from_numpy(ys)
                def loss(v):
                    v_t = torch.tensor(v, dtype=torch.float32, requires_grad=True)
                    p = [b["p0"][i] + sum(v_t[1 + j] * b["tau"][i][S[j]:S[j]+1] for j in range(len(S))) for i in range(6)]
                    l = ((fwd(p, xs_t)[0].double() + v_t[0].double() - ys_t) ** 2).mean()
                    l.backward()
                    return float(l.detach()), v_t.grad.double().numpy()
                best = None
                for v0 in (np.r_[ys.mean(), np.zeros(len(S))], lin):
                    r = minimize(loss, v0, jac=True, method="L-BFGS-B", options={"maxiter": 200})
                    if best is None or r.fun < best.fun:
                        best = r
                pb = merged(best.x[1:], best.x[0])
                rows.append(dict(seed=seed, base=name, fam=task["fam"], task=task["t"], n=n, method="ws_fit", nmse=nmse(pb[64:], yq)))
                # (d) retrieval over all 12 donors by LOO
                bl, bk = np.inf, None
                for k in range(K):
                    Ak = np.c_[np.ones(n), fall[:n, k]]
                    H = Ak @ np.linalg.pinv(Ak)
                    res = (ys - H @ ys) / np.maximum(1 - np.diag(H), 1e-9)
                    if (res ** 2).mean() < bl:
                        bl, bk = (res ** 2).mean(), k
                co = np.linalg.lstsq(np.c_[np.ones(n), fall[:n, bk]], ys, rcond=None)[0]
                rows.append(dict(seed=seed, base=name, fam=task["fam"], task=task["t"], n=n, method="retr", nmse=nmse(co[0] + co[1] * fall[64:, bk], yq)))
        for n in (32, 64):
            sc_inputs.append((task, n))
    # (e) scratch: batched over all tasks per support size
    for n in (32, 64):
        items = [(t, nn) for t, nn in sc_inputs if nn == n]
        M = len(items)
        Xs = torch.from_numpy(np.stack([t["x"][:n] for t, _ in items]))
        Ys = torch.from_numpy(np.stack([t["y"][:n] for t, _ in items])).float()
        ym = Ys.mean(1, keepdim=True)
        gsc = torch.Generator().manual_seed(s_init + n)
        P = fit(init_params(gsc, M), Xs, Ys - ym, 1000, 3e-3, wd=1e-4, batch=None)
        with torch.no_grad():
            pq = (fwd(P, torch.from_numpy(np.stack([t["x"][64:] for t, _ in items]))) + ym).numpy().astype(np.float64)
        for i, (t, _) in enumerate(items):
            for name in bases:
                rows.append(dict(seed=seed, base=name, fam=t["fam"], task=t["t"], n=n, method="scratch", nmse=nmse(pq[i], t["y"][64:])))
    meta = {name: dict(probe_nmse=b["probe_nmse"], trunk_drift=b["drift"]) for name, b in bases.items()}
    return rows, meta


def main():
    out = HERE
    t0 = time.time()
    allrows, metas = [], {}
    for seed in SEEDS:
        ts = time.time()
        rows, meta = run_seed(seed)
        allrows += rows; metas[seed] = meta
        print(f"seed {seed} done {time.time()-ts:.0f}s", flush=True)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    summ = {"seeds": {}, "versions": dict(torch=torch.__version__, numpy=np.__version__), "wall_s": time.time() - t0}
    for seed in SEEDS:
        d = {"meta": {b: dict(probe_nmse_median=float(np.median(m["probe_nmse"])), trunk_drift_median=float(np.median(m["trunk_drift"])),
                              probe_nmse=m["probe_nmse"], trunk_drift=m["trunk_drift"]) for b, m in metas[seed].items()}}
        for base in ("pre", "rand", "pre_lowlr"):
            for famset, fams in (("linear", ("lin2", "lin3")), ("prod", ("prod",)), ("tanh", ("tanh",))):
                for method in ("ws_zs", "fs_zs", "ws_fit", "fs_fit", "retr", "scratch"):
                    for n in (0, 32, 64):
                        v = [r["nmse"] for r in allrows if r["seed"] == seed and r["base"] == base and r["fam"] in fams and r["method"] == method and r["n"] == n]
                        if v:
                            d[f"{base}|{famset}|{method}|{n}"] = float(np.median(v))
            ws, fs = d[f"{base}|linear|ws_zs|0"], d[f"{base}|linear|fs_zs|0"]
            d[f"{base}|primary_ratio"] = ws / fs
            d[f"{base}|primary_pass"] = bool(ws <= 2 * fs)
        summ["seeds"][seed] = d
    pre = [summ["seeds"][s]["pre|primary_pass"] for s in SEEDS]
    rnd = [summ["seeds"][s]["rand|primary_pass"] for s in SEEDS]
    summ["gate"] = "PASS" if all(pre) else ("PARTIAL" if any(pre) or all(rnd) else "FAIL")
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({s: {k: v for k, v in summ["seeds"][s].items() if k != "meta"} for s in SEEDS}, indent=1))
    print("GATE", summ["gate"], "wall", summ["wall_s"])


if __name__ == "__main__":
    main()
