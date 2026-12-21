"""Exp 57: is Exp 56's flat 32->64 donor curve a label ceiling or redundant donors? See README.md.

Same seeds, held-out classes, donor tasks and target tasks as Exp 56 (donor i of the
64-donor CIFAR-10 bank uses the same training seed). Libraries are nested prefixes.
Two tests on the same target tasks:
  ceiling:   support n = 32, 128, 512, 2048 for same16/32/64.
  diversity: same-sized libraries that swap CIFAR-10 donors for CIFAR-100 / SVHN donors.
"""
import csv, gc, json, os, sys, time, warnings
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ["ORIGIN_CIFAR_DIR"]); EXTRA = Path(os.environ["ORIGIN_EXTRA_DIR"])
SUFFIX = os.environ.get("ORIGIN_OUTPUT_SUFFIX", "")
NS = tuple(int(v) for v in os.environ.get("ORIGIN_NS", "32,128,512,2048").split(","))
QUICK = os.environ.get("ORIGIN_QUICK") == "1"  # local smoke test: 1 task, tiny donors
DEV = "cuda"
SEEDS = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3]
SUPER = [{2, 3, 4, 5, 6, 7}, {3, 4, 5, 7}, {0, 8}, {2, 6}]
torch.backends.cudnn.benchmark = True

xtr, ytr = (np.load(DATA / "train.npz")[k] for k in "xy")
xte, yte = (np.load(DATA / "test.npz")[k] for k in "xy")
assert xtr.shape == (50000, 32, 32, 3), xtr.shape
mean = xtr.reshape(-1, 3).mean(0) / 255; std = xtr.reshape(-1, 3).std(0) / 255


def to_gpu(x):  # every donor sees CIFAR-10 normalisation; the domain shift is the point
    t = torch.tensor(x, device=DEV).permute(0, 3, 1, 2).float() / 255
    return (t - torch.tensor(mean, device=DEV).view(1, 3, 1, 1).float()) / torch.tensor(std, device=DEV).view(1, 3, 1, 1).float()


XTR, XTE = to_gpu(xtr), to_gpu(xte)


class BN(nn.BatchNorm2d):
    def forward(self, x):
        with torch.backends.cudnn.flags(enabled=False):
            return super().forward(x)


class Net(nn.Module):
    def __init__(self, out):
        super().__init__()
        layers, c = [], 3
        for o in (32, 64, 128):
            layers += [nn.Conv2d(c, o, 3, padding=1), BN(o), nn.ReLU(), nn.MaxPool2d(2)]; c = o
        self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(128, out)

    def forward(self, x):
        return self.head(self.body(x))


def flip(x):
    m = torch.rand(len(x), device=DEV) < 0.5
    return torch.where(m.view(-1, 1, 1, 1), x.flip(3), x)


def train_donor(x, y, out, seed, epochs=1 if QUICK else 6):
    torch.manual_seed(seed)
    net = Net(out).to(DEV); opt = torch.optim.Adam(net.parameters(), 2e-3); yt = torch.tensor(y, device=DEV)
    for _ in range(epochs):
        for b in torch.randperm(len(x), device=DEV).split(256):
            lo = net(flip(x[b]))
            loss = F.cross_entropy(lo, yt[b]) if out > 1 else F.binary_cross_entropy_with_logits(lo[:, 0], yt[b].float())
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def score(net, x):
    return torch.cat([net(b)[:, 0] for b in x.split(4096)]).cpu().numpy()


@torch.no_grad()
def respond(net, x):
    L, Fe = [], []
    for b in x.split(2048):
        f = net.body(b); L.append(net.head(f).clamp(-12, 12).cpu().numpy()); Fe.append(f.cpu().numpy())
    return np.concatenate(L), np.concatenate(Fe)


def key(t):
    kind, cls = t; cls = tuple(sorted(int(c) for c in cls))
    return ("ovr" if kind == "super" and len(cls) == 1 else kind), cls


def donor_tasks(seen, rng, requested=64):
    """Exp 56's generator with ORIGIN_DONORS=64 (prefixes are its 16/32 lists)."""
    tasks, keys = [], set()
    def add(t):
        if key(t) not in keys: keys.add(key(t)); tasks.append(t)
    for c in seen: add(("ovr", {int(c)}))
    for s in SUPER:
        ch = s & set(seen)
        if 1 < len(ch) < len(seen): add(("super", ch))
    for _ in range(4): add(("multi", [int(c) for c in rng.choice(seen, 4, replace=False)]))
    while len(tasks) < requested:
        if rng.random() < 0.5:
            k = int(rng.integers(2, min(6, len(seen)) + 1)); add(("super", set(int(c) for c in rng.choice(seen, k, replace=False))))
        else:
            add(("multi", [int(c) for c in rng.choice(seen, 4, replace=False)]))
    return tasks


def train_task(x, y, task, seed):
    t, cls = task
    if t == "multi":
        idx = np.where(np.isin(y, cls))[0]
        return train_donor(x[torch.tensor(idx, device=DEV)], np.searchsorted(np.sort(cls), y[idx]), 4, seed)
    return train_donor(x, np.isin(y, list(cls)).astype(np.int64), 1, seed)


def other_bank(name, seed, base):
    """16 donors from another dataset: CIFAR-100 coarse one-vs-rest, or SVHN digit one-vs-rest + digit groups."""
    d = np.load(EXTRA / f"{name}.npz"); x, y = d["x"], d["y"]
    r = np.random.default_rng(base + seed); idx = r.permutation(len(x))[:30000]
    tr, ck = idx[:25000], idx[25000:]
    if name == "cifar100":
        tasks = [("ovr", {int(c)}) for c in r.choice(20, 16, replace=False)]
    else:
        tasks, keys = [("ovr", {c}) for c in range(10)], set()
        while len(tasks) < 16:
            s = frozenset(int(c) for c in r.choice(10, int(r.integers(2, 6)), replace=False))
            if s not in keys: keys.add(s); tasks.append(("super", set(s)))
    xg = to_gpu(x[tr]); xc = to_gpu(x[ck]); bank, aucs = [], []
    for i, t in enumerate(tasks):
        net = train_task(xg, y[tr], t, base * 1000 + seed * 100 + i)  # never collides with CIFAR-10 donor seeds
        aucs.append(roc_auc_score(np.isin(y[ck], list(t[1])), score(net, xc))); bank.append(net)
    del xg, xc; torch.cuda.empty_cache()
    return bank, tasks, float(np.median(aucs))


def target_tasks(seen, held, rng):
    A = []
    while len(A) < 6:
        k1, k2 = rng.integers(1, 3, 2); c = rng.choice(seen, k1 + k2, replace=False)
        t = (sorted(c[:k1].tolist()), sorted(c[k1:].tolist()))
        if t not in A and t[::-1] not in A: A.append(t)
    B = [([int(h)], [int(c)]) for h in held for c in rng.choice(seen, 2, replace=False)] + [([int(held[0])], [int(held[1])])]
    return [("A", t) for t in A] + [("B", t) for t in B]


def logcv(x, y, seed):
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 3, 7), cv=StratifiedKFold(4, shuffle=True, random_state=seed),
                                                                scoring="roc_auc", max_iter=300)).fit(x, y)


def scratch(xs, ys, seed, steps):
    torch.manual_seed(seed); net = Net(1).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=5e-4); yt = torch.tensor(ys, device=DEV).float(); net.train()
    for _ in range(steps):
        b = torch.randperm(len(xs), device=DEV)[:256]
        loss = F.binary_cross_entropy_with_logits(net(flip(xs[b]))[:, 0], yt[b]); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def libraries():
    s, c, v = list(range(64)), list(range(64, 80)), list(range(80, 96))
    return {"same16": s[:16], "same32": s[:32], "same64": s,
            "c100_16": c, "svhn_16": v,
            "same16+c100_16": s[:16] + c, "same16+svhn_16": s[:16] + v, "mix32": s[:16] + c[:8] + v[:8],
            "mix64": s[:32] + c + v}


def main():
    out = HERE / f"results{SUFFIX}.csv"; diag_path = HERE / f"donor_diagnostics{SUFFIX}.json"
    rows = list(csv.DictReader(open(out))) if out.exists() else []
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    libs = libraries(); per_task = len(NS) * 2 * (2 * len(libs) + 1)
    print(f"seeds {SEEDS} | n {NS} | {len(libs)} libraries | {per_task} rows per task | resume {len(rows)} rows", flush=True)
    for seed in SEEDS:
        t0 = time.time(); rng = np.random.default_rng(seed)
        held = sorted(rng.choice(10, 2, replace=False).tolist()); seen = [c for c in range(10) if c not in held]
        specs = target_tasks(seen, held, np.random.default_rng(1000 + seed))[: 1 if QUICK else None]
        done = {(r["family"], r["pos"], r["neg"]) for r in rows if int(r["seed"]) == seed}
        todo = [(i, f, p, q) for i, (f, (p, q)) in enumerate(specs) if (f, "+".join(map(str, p)), "+".join(map(str, q))) not in done]
        if not todo:
            print(f"seed {seed}: complete, skipping", flush=True); continue
        order = rng.permutation(50000); dpool, tpool = order[:30000], order[30000:]
        dpool = dpool[np.isin(ytr[dpool], seen)]
        rng.permutation(1024)  # Exp 56 drew its pixel permutation here; keep the rng stream identical
        tasks = donor_tasks(seen, rng)
        xd = XTR[torch.tensor(dpool, device=DEV)]
        bank = [train_task(xd, ytr[dpool], t, seed * 100 + i) for i, t in enumerate(tasks)]
        del xd; torch.cuda.empty_cache()
        c100, c100_tasks, c100_auc = other_bank("cifar100", seed, 5000)
        svhn, svhn_tasks, svhn_auc = other_bank("svhn", seed, 7000)
        bank += c100 + svhn
        mte = np.isin(yte, seen); xs_te = XTE[torch.tensor(np.where(mte)[0], device=DEV)]
        own = [roc_auc_score(np.isin(yte[mte], list(c)), score(n, xs_te)) for n, (t, c) in zip(bank[:64], tasks) if t != "multi"]
        diag[str(seed)] = {"held": held, "cifar10_donors": [(t, sorted(int(v) for v in c)) for t, c in tasks],
                           "cifar100_coarse": [sorted(c)[0] for _, c in c100_tasks], "svhn_tasks": [sorted(c) for _, c in svhn_tasks],
                           "own_task_auc_median": {"cifar10": float(np.median(own)), "cifar100": c100_auc, "svhn": svhn_auc}}
        print(f"seed {seed} held {held} 96 donors {time.time()-t0:.0f}s", diag[str(seed)]["own_task_auc_median"], flush=True)
        xtp = XTR[torch.tensor(tpool, device=DEV)]
        R = [(respond(n, xtp), respond(n, XTE)) for n in bank]  # train rows indexed by tpool position
        del bank, c100, svhn, xtp, xs_te; gc.collect(); torch.cuda.empty_cache()
        pos_of = {int(v): i for i, v in enumerate(tpool)}
        def cat(ids, part, which, idx):  # part: 0 train(tpool) 1 test; which: 0 logits 1 features
            return np.concatenate([R[i][part][which][idx] for i in ids], 1)
        for task_idx, fam, pos, neg in todo:
            q = np.where(np.isin(yte, pos + neg))[0]; yq = np.isin(yte[q], pos).astype(int)
            for n in NS:
                for draw in range(2):
                    ep = seed * 10000 + task_idx * 100 + NS.index(n) * 10 + draw; sr = np.random.default_rng(ep)
                    s = np.concatenate([sr.choice(tpool[np.isin(ytr[tpool], side)], n // 2, replace=False) for side in (pos, neg)])
                    ys = np.isin(ytr[s], pos).astype(int); si = np.array([pos_of[int(v)] for v in s])
                    res = {}
                    for lib, ids in libs.items():
                        for which, m in ((0, "dense_logit"), (1, "feat_probe")):
                            res[(lib, m)] = logcv(cat(ids, 0, which, si), ys, ep).decision_function(cat(ids, 1, which, q))
                    res[("none", "scratch")] = score(scratch(XTR[torch.tensor(s, device=DEV)], ys, ep, 150 if n <= 128 else 600), XTE[torch.tensor(q, device=DEV)])
                    for (lib, m), p in res.items():
                        rows.append(dict(seed=seed, family=fam, pos="+".join(map(str, pos)), neg="+".join(map(str, neg)), n=n, draw=draw,
                                         library=lib, n_donors=len(libs.get(lib, [])), method=m, auc=float(roc_auc_score(yq, p))))
            tmp = out.with_suffix(".tmp")
            with open(tmp, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            os.replace(tmp, out); diag_path.write_text(json.dumps(diag, indent=1))
            print(f"  seed {seed} {fam} {pos} vs {neg} done ({len(rows)} rows) {time.time()-t0:.0f}s", flush=True)
        del R; gc.collect()
    mine = [r for r in rows if int(r["seed"]) in SEEDS]
    want = len(SEEDS) * (1 if QUICK else 11) * per_task
    print(("COMPLETE" if len(mine) == want else "INCOMPLETE") + f": {len(mine)}/{want} rows for seeds {SEEDS}", flush=True)
    if len(mine) != want: raise SystemExit(1)


if __name__ == "__main__":
    main()
