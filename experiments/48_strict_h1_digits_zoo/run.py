"""Exp 48: strict H1 on a locally trained digits model zoo. See PROTOCOL.md."""
import os, sys, json, itertools, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
D_IN, H = 64, 32
P = D_IN * H + H + H + 1
SEEDS = [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4]


def unpack(w):  # w: (M,P) -> W1 (M,64,32), b1 (M,32), w2 (M,32), b2 (M,)
    M = w.shape[0]; i = D_IN * H
    return w[:, :i].reshape(M, D_IN, H), w[:, i:i + H], w[:, i + H:i + 2 * H], w[:, -1]


def pack(W1, b1, w2, b2):
    return torch.cat([W1.reshape(W1.shape[0], -1), b1, w2, b2[:, None]], 1)


def init(M, gen):
    b1 = 1 / np.sqrt(D_IN); b2 = 1 / np.sqrt(H)
    u = lambda shape, b: (torch.rand(shape, generator=gen) * 2 - 1) * b
    return pack(u((M, D_IN, H), b1), u((M, H), b1), u((M, H), b2), u((M,), b2))


def logits(w, X):
    W1, b1, w2, b2 = unpack(w)
    h = F.relu(torch.einsum("nd,mdh->mnh", X, W1) + b1[:, None, :])
    return torch.einsum("mnh,mh->mn", h, w2) + b2[:, None]


def train(w0, X, Y):  # Y (M,N) float
    w = w0.clone().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=1e-2, weight_decay=1e-4)
    for _ in range(400):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits(w, X), Y, reduction="mean") * w.shape[0]
        loss.backward(); opt.step()
    return w.detach()


def align(w):
    W1, b1, w2, b2 = unpack(w)
    feat = torch.cat([W1, b1[:, None, :]], 1).numpy()  # (M,65,32)
    perms = np.tile(np.arange(H), (len(w), 1))
    ref = feat[0]
    for rnd in range(6):
        for m in range(len(w)):
            cost = -feat[m].T @ ref  # (32 units of m) x (32 units of ref)
            r, c = linear_sum_assignment(cost)
            p = np.empty(H, int); p[c] = r; perms[m] = p
        ref = np.mean([feat[m][:, perms[m]] for m in range(len(w))], 0)
    idx = torch.as_tensor(perms)
    W1a = torch.gather(W1, 2, idx[:, None, :].expand(-1, D_IN, -1))
    return pack(W1a, torch.gather(b1, 1, idx), torch.gather(w2, 1, idx), b2)


def flip(w):
    W1, b1, w2, b2 = unpack(w)
    return pack(W1, b1, -w2, -b2)


def hypernet(D, Wt, seed):
    mu, sd = Wt.mean(0), Wt.std(0).clamp_min(1e-6)
    Z = (Wt - mu) / sd
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(10, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                              torch.nn.ReLU(), torch.nn.Linear(256, P))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    for _ in range(3000):
        opt.zero_grad(); loss = F.mse_loss(net(D), Z); loss.backward(); opt.step()
    return lambda d: (net(d) * sd + mu).detach()


def ridge(D, Wt, lam=1.0):
    A = torch.cat([D, torch.ones(len(D), 1)], 1).double()
    B = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1], dtype=torch.float64), A.T @ Wt.double())
    return lambda d: (torch.cat([d, torch.ones(len(d), 1)], 1).double() @ B).float()


def nearest(D, d, k):
    dist = (D[None, :, :] != d[:, None, :]).sum(-1)  # (T, Z)
    return torch.stack([torch.as_tensor(np.argsort(r.numpy(), kind="stable")[:k]) for r in dist])


def methods(zoo_w, zoo_d, targets_d, seed):
    """zoo_w aligned? no: raw weights. returns dict name->(T,P) weights."""
    aw = align(zoo_w)
    W = torch.cat([aw, flip(aw)]); Dd = torch.cat([zoo_d, 1 - zoo_d])
    Wraw = torch.cat([zoo_w, flip(zoo_w)])
    out = {"SYN": hypernet(Dd, W, seed)(targets_d), "RIDGE": ridge(Dd, W)(targets_d)}
    out["RET"] = Wraw[nearest(Dd, targets_d, 1)[:, 0]]
    out["INTERP"] = W[nearest(Dd, targets_d, 3)].mean(1)
    out["MEAN"] = W.mean(0, keepdim=True).expand(len(targets_d), -1)
    return out


def score(w, X, Y):
    with torch.no_grad():
        L = logits(w, X).numpy()
    y = Y.numpy()
    return [(roc_auc_score(y[i], L[i]), float(((L[i] > 0) == (y[i] > .5)).mean())) for i in range(len(L))]


def run_seed(seed):
    rng = np.random.default_rng(seed)
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-6)
    Xtr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); Xte = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    desc = lambda S: torch.tensor([[1.0 if c in s else 0.0 for c in range(10)] for s in S])
    lab = lambda S, yy: torch.tensor(np.array([np.isin(yy, list(s)) for s in S]), dtype=torch.float32)
    pool = {k: [frozenset(c) for c in itertools.combinations(range(10), k)] for k in (2, 3, 4, 5)}
    targets = [pool[k][i] for k in (2, 3, 4, 5) for i in rng.choice(len(pool[k]), 5, replace=False)]
    banned = set(targets) | {frozenset(range(10)) - t for t in targets}
    rest = [s for k in (2, 3, 4, 5) for s in pool[k] if s not in banned]
    zoo = [rest[i] for i in rng.choice(len(rest), 120, replace=False)]
    hom_tasks = zoo[:12]
    dT = desc(targets); YteT = lab(targets, yte)
    rows = []
    for regime in ("indep", "shared"):
        gen = torch.Generator().manual_seed(seed * 1000 + (0 if regime == "indep" else 1))
        if regime == "indep":
            w0_zoo, w0_hom, w0_t, w_rand = init(120, gen), init(48, gen), init(20, gen), init(20, gen)
        else:
            s0 = init(1, gen)
            w0_zoo, w0_hom, w0_t, w_rand = s0.expand(120, -1), s0.expand(48, -1), s0.expand(20, -1), s0.expand(20, -1)
        t0 = time.time()
        zw = train(w0_zoo, Xtr, lab(zoo, ytr))
        extra = [t for t in hom_tasks for _ in range(4)]
        hw = train(w0_hom, Xtr, lab(extra, ytr))
        tw = train(w0_t, Xtr, lab(targets, ytr))
        zd = desc(zoo)
        conds = {"main120": (zw, zd), "het60": (zw[:60], zd[:60]),
                 "hom60": (torch.cat([zw[:12], hw]), torch.cat([zd[:12], desc(extra)]))}
        res = {}
        for cname, (cw, cd) in conds.items():
            for m, w in methods(cw, cd, dT, seed).items():
                res[(cname, m)] = w
        res[("ref", "RAND")] = w_rand; res[("ref", "TRAINED")] = tw
        zoo_auc = np.mean([a for a, _ in score(zw, Xte, lab(zoo, yte))])
        for (cname, m), w in res.items():
            for ti, (auc, acc) in enumerate(score(w, Xte, YteT)):
                rows.append(dict(seed=seed, regime=regime, zoo=cname, method=m, target=ti,
                                 S="".join(map(str, sorted(targets[ti]))), size=len(targets[ti]), auc=auc, acc=acc))
        print(f"seed {seed} {regime} done {time.time()-t0:.0f}s zoo-member test AUC {zoo_auc:.4f}", flush=True)
    return rows


if __name__ == "__main__":
    import csv
    allrows = []
    for s in SEEDS:
        allrows += run_seed(s)
    out = os.path.join(HERE, f"results_{'_'.join(map(str, SEEDS))}.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(allrows[0])); wr.writeheader(); wr.writerows(allrows)
    print("wrote", out)
