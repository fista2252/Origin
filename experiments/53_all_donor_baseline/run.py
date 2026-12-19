"""Exp 53: trained_compiler vs dense all-donor baselines (see PROTOCOL.md). Usage: python run.py [banks...]"""
import csv, importlib.util, itertools, json, sys, time, warnings
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E47 = ROOT / "experiments/47_five_bank_replication"
sys.path[:0] = [str(ROOT / "experiments/09_donor_compiler"), str(ROOT / "audits/five_bank_hierarchical_rng")]
spec = importlib.util.spec_from_file_location("exp47run", E47 / "run.py")
e47 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e47)
import seed_plan as sp
from compiler import load_banks, solve, predict, candidates, responses
from source import DONORS, uniform, truths
from sklearn.linear_model import LassoCV, ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SUPPORTS = (32, 64)
SPECS = candidates(DONORS)
P2 = list(itertools.combinations(range(DONORS), 2))
P3 = list(itertools.combinations(range(DONORS), 3))


def poly(z, deg):
    f = [z, z ** 2, np.stack([z[:, i] * z[:, j] for i, j in P2], 1)]
    if deg == 3:
        f.append(np.stack([z[:, i] * z[:, j] * z[:, k] for i, j, k in P3], 1))
    return np.concatenate(f, 1)


def std_fit(Xs, Xq):
    m, s = Xs.mean(0), np.maximum(Xs.std(0), 1e-8)
    return (Xs - m) / s, (Xq - m) / s


def ridge_loo(Xs, ys, Xq):
    Xs, Xq = std_fit(Xs, Xq)
    n = len(ys); ym = ys.mean(); yc = ys - ym
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    Uy = U.T @ yc
    best = None
    for lam in np.logspace(-6, 4, 41) * n:
        d = S ** 2 / (S ** 2 + lam)
        fit = U @ (d * Uy)
        h = (U ** 2) @ d + 1 / n
        loo = np.mean(((yc - fit) / np.maximum(1 - h, 1e-9)) ** 2)
        if best is None or loo < best[0]:
            best = (loo, lam)
    lam = best[1]
    beta = Vt.T @ (S / (S ** 2 + lam) * Uy)
    return ym + Xq @ beta


def sk_fit(model, Xs, ys, Xq):
    Xs, Xq = std_fit(Xs, Xq)
    return model.fit(Xs, ys).predict(Xq)


def hidden(bank, x):
    with torch.inference_mode():
        h = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).expand(DONORS, -1, -1)
        for i in range(3):
            h = F.gelu(torch.bmm(h, bank.W[i]) + bank.B[i], approximate="tanh")
        return h.permute(1, 0, 2).reshape(len(x), -1).numpy().astype(np.float64)


def off_grammar(b, mean, std):
    fams = (("sin_sum", 2), ("ratio", 2), ("max3", 3), ("compose", 2), ("unrelated", 1))
    for fi, (fam, arity) in enumerate(fams):
        groups = list(itertools.combinations(range(DONORS), arity))
        np.random.default_rng([sp.TASK[b], 1000 + fi]).shuffle(groups)
        for gi, group in enumerate(groups[:8]):
            for t in range(2):
                key = [t, 1000 + fi, gi]
                rng = np.random.default_rng([sp.TASK[b], *key])
                x = np.concatenate((uniform(np.random.default_rng([sp.SUPPORT[b], *key]), 64),
                                    uniform(np.random.default_rng([sp.QUERY[b], *key]), 1024)))
                z = (truths(x, sp.TRUTH_RELEVANT[b]) - mean[:DONORS]) / std[:DONORS]
                a = z[:, group].astype(np.float64)
                w = rng.uniform(0.8, 1.5, arity) * rng.choice([-1, 1], arity)
                if fam == "sin_sum":
                    y = np.sin(a @ w)
                elif fam == "ratio":
                    y = a[:, 0] / (1 + a[:, 1] ** 2)
                elif fam == "max3":
                    y = a.max(1)
                elif fam == "compose":
                    W1, b1, W2 = rng.normal(size=32), rng.normal(size=32), rng.normal(size=32) / np.sqrt(32)
                    g = lambda u: np.tanh(np.outer(u, W1) + b1) @ W2
                    y = g(a @ w) / g(np.linspace(-3, 3, 201)).std()
                else:
                    y = truths(x, [sp.TASK[b], 2000, gi, t])[:, 0].astype(np.float64)
                yield {"family": fam, "seed": t, "group": group, "x": x, "y": y + rng.uniform(-0.35, 0.35), "z": z}


def nmse(y, p):
    return float(np.mean((y - p) ** 2) / y.var())


def run(b):
    banks, mean, std = load_banks(E47 / f"bank{b}/bank.pt")
    bank = banks["trained"]
    tasks = list(e47.episodes(b, mean, std)) + list(off_grammar(b, mean, std))
    rows, t0 = [], time.time()
    for ti, task in enumerate(tasks):
        x, y = task["x"], task["y"].astype(np.float64)
        Z, H = responses(bank, x), hidden(bank, x)
        yq = y[64:]
        for n in SUPPORTS:
            zs, zq, ys = Z[:n], Z[64:], y[:n]
            kf = KFold(5, shuffle=True, random_state=0)
            sol = solve(zs, ys, SPECS)
            preds = {"trained_compiler": predict(zq, sol),
                     "ridge_lin": ridge_loo(zs, ys, zq),
                     "ridge_poly2": ridge_loo(poly(zs, 2), ys, poly(zq, 2)),
                     "ridge_poly3": ridge_loo(poly(zs, 3), ys, poly(zq, 3)),
                     "lasso_poly2": sk_fit(LassoCV(alphas=60, cv=kf, max_iter=20000), poly(zs, 2), ys, poly(zq, 2)),
                     "enet_poly2": sk_fit(ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=60, cv=kf, max_iter=20000),
                                          poly(zs, 2), ys, poly(zq, 2)),
                     "ridge_hidden": ridge_loo(H[:n], ys, H[64:])}
            for m, p in preds.items():
                rows.append({"bank": b, "family": task["family"], "seed": task["seed"],
                             "group": "-".join(map(str, task["group"])), "support": n, "method": m,
                             "nmse": nmse(yq, p),
                             "selected": "-".join(map(str, sol[0])) if m == "trained_compiler" else ""})
        if (ti + 1) % 24 == 0:
            print(f"bank {b}: {ti + 1}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    with (HERE / f"results_bank{b}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    import sklearn, scipy
    (HERE / "versions.json").write_text(json.dumps({"torch": torch.__version__, "numpy": np.__version__,
                                                    "sklearn": sklearn.__version__, "scipy": scipy.__version__,
                                                    "python": sys.version}, indent=2))
    for b in map(int, sys.argv[1:] or range(5)):
        run(b)
