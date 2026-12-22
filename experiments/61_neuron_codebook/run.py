"""Exp 61 (K1): do independently trained networks share a small neuron codebook once permutation symmetry is removed?

Usage: python run.py DATASET REP [REP ...]     DATASET in {fmnist, cifar10}; ORIGIN_QUICK=1 uses sklearn digits (smoke test).
Per rep: train M MLPs (in -> 256 -> 256 -> 256 -> 10, ReLU) from different seeds and data orders, align every model to model 0
by activation matching (Hungarian), write each neuron as (unit incoming vector [w, b]) x (norm), then replace the unit
vectors of one layer by their nearest code from a spherical k-means codebook and measure test accuracy.
Rows: one per (layer, mode, m, K, split). See README for the pre-registered gates.
"""
import csv, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

QUICK = os.environ.get("ORIGIN_QUICK") == "1"
OUT = Path(__file__).resolve().parent / f"results{os.environ.get('ORIGIN_OUTPUT_SUFFIX', '')}.csv"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
M = 8 if QUICK else 50                     # models per population
H = 32 if QUICK else 256                   # hidden width
EPOCHS = 3 if QUICK else 20
MS = [1, 2, 4, 8] if QUICK else [1, 2, 5, 10, 25, 50]       # models in the codebook
KS = [4, 8, 16, 32, 64, 128] if QUICK else [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
HELD = 2 if QUICK else 10                  # held-out models for the generalisation test
RS = [1, 2, 4, 8, 16] if QUICK else [1, 2, 4, 8, 16, 32, 64, 128, 256]   # subspace ranks
FIELDS = ["dataset", "rep", "layer", "mode", "m", "K", "split", "n_models", "acc_orig", "acc_q", "drop", "bits_per_neuron"]


def load(name):
    if QUICK:
        from sklearn.datasets import load_digits
        d = load_digits(); X = d.data.astype(np.float32) / 16; y = d.target
        return X[:1400], y[:1400], X[1400:], y[1400:]
    import torchvision
    cls = {"fmnist": torchvision.datasets.FashionMNIST, "cifar10": torchvision.datasets.CIFAR10}[name]
    root = "/kaggle/working/exp61_data" if Path("/kaggle").exists() else str(Path(__file__).parent / "data")
    tr, te = cls(root, train=True, download=True), cls(root, train=False, download=True)
    f = lambda ds: (np.asarray(ds.data, np.float32).reshape(len(ds.data), -1) / 255, np.asarray(ds.targets))
    (Xtr, ytr), (Xte, yte) = f(tr), f(te)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte


def fwd(Ws, bs, X, upto=None):
    """Ws[l]: [B, out, in]; X: [n, d] shared or [B, n, d]. Returns logits (or hidden activations of layer `upto`)."""
    h = X if X.dim() == 3 else X.expand(Ws[0].shape[0], -1, -1)
    for l, (W, b) in enumerate(zip(Ws, bs)):
        h = torch.baddbmm(b[:, None, :], h, W.transpose(1, 2))
        if l < len(Ws) - 1:
            h = torch.relu(h)
            if upto == l:
                return h
    return h


def train(Xtr, ytr, seed):
    g = torch.Generator().manual_seed(seed)
    dims = [Xtr.shape[1], H, H, H, 10]
    Ws = [(torch.randn(M, o, i, generator=g) * (2 / i) ** .5).to(DEV).requires_grad_() for i, o in zip(dims[:-1], dims[1:])]
    bs = [torch.zeros(M, o, device=DEV, requires_grad=True) for o in dims[1:]]
    opt = torch.optim.Adam(Ws + bs, lr=1e-3)
    X, y = torch.tensor(Xtr, device=DEV), torch.tensor(ytr, device=DEV)
    n, bsz = len(X), 128
    for _ in range(EPOCHS):
        perm = torch.stack([torch.randperm(n, generator=g) for _ in range(M)]).to(DEV)   # own data order per model
        for s in range(0, n - bsz + 1, bsz):
            idx = perm[:, s:s + bsz]
            out = fwd(Ws, bs, X[idx])
            loss = torch.nn.functional.cross_entropy(out.reshape(-1, 10), y[idx].reshape(-1), reduction="sum") / bsz
            opt.zero_grad(); loss.backward(); opt.step()
    return [W.detach() for W in Ws], [b.detach() for b in bs]


@torch.no_grad()
def accuracy(Ws, bs, X, y):
    return (fwd(Ws, bs, X).argmax(-1) == y).float().mean(1).cpu().numpy()


@torch.no_grad()
def align(Ws, bs, Xa):
    """Permute hidden units of models 1..M-1 to match model 0, layer by layer (activation correlation + Hungarian)."""
    Ws, bs = [W.clone() for W in Ws], [b.clone() for b in bs]
    for l in range(3):
        A = fwd(Ws, bs, Xa, upto=l)                              # [M, n, H]
        A = (A - A.mean(1, keepdim=True)) / (A.std(1, keepdim=True) + 1e-6)
        C = torch.einsum("mnh,nk->mhk", A, A[0]) / A.shape[1]    # corr of model m unit h with model 0 unit k
        for m in range(1, len(Ws[0])):
            r, c = linear_sum_assignment(-C[m].cpu().numpy())
            p = torch.as_tensor(r[np.argsort(c)], device=DEV)    # unit of model m that goes to slot k
            Ws[l][m] = Ws[l][m][p]; bs[l][m] = bs[l][m][p]; Ws[l + 1][m] = Ws[l + 1][m][:, p]
    return Ws, bs


def unit_rows(Ws, bs, l):
    V = torch.cat([Ws[l], bs[l][:, :, None]], 2)                 # [M, H, in+1]
    nrm = V.norm(dim=2, keepdim=True)
    return V / (nrm + 1e-12), nrm


def kmeans(V, K, seed, iters=30):
    """Spherical k-means on unit rows V [N, d]."""
    K = min(K, len(V))
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = V[torch.randperm(len(V), generator=g)[:K].to(V.device)].clone()
    for _ in range(iters):
        a = (V @ C.T).argmax(1)
        S = torch.zeros_like(C).index_add_(0, a, V)
        empty = S.norm(dim=1) < 1e-9
        S[empty] = V[torch.randint(len(V), (int(empty.sum()),), generator=g).to(V.device)]
        C = S / S.norm(dim=1, keepdim=True)
    return C


@torch.no_grad()
def quantized_acc(Ws, bs, l, C, models, X, y):
    U, nrm = unit_rows([W[models] for W in Ws], [b[models] for b in bs], l)
    Q = C[(U @ C.T).argmax(2)] * nrm                             # nearest code, original scale
    W2 = [W[models].clone() for W in Ws]; b2 = [b[models].clone() for b in bs]
    W2[l], b2[l] = Q[:, :, :-1].contiguous(), Q[:, :, -1].contiguous()
    return accuracy(W2, b2, X, y)


@torch.no_grad()
def subspace_acc(Ws, bs, l, fit_models, models, r, X, y):
    """Baseline (shared weight subspace): project every raw neuron [w, b] onto the top-r principal directions of the
    pooled neurons of fit_models (mean included). Costs r coefficients per neuron (16 bits each)."""
    V = torch.cat([Ws[l], bs[l][:, :, None]], 2)
    P = V[fit_models].reshape(-1, V.shape[2]); mu = P.mean(0)
    B = torch.linalg.svd(P - mu, full_matrices=False)[2][:r]              # [r, d]
    Q = mu + (V[models] - mu) @ B.T @ B
    W2 = [W[models].clone() for W in Ws]; b2 = [b[models].clone() for b in bs]
    W2[l], b2[l] = Q[:, :, :-1].contiguous(), Q[:, :, -1].contiguous()
    return accuracy(W2, b2, X, y)


def run(dataset, rep, data):
    t0 = time.time(); rows = []
    Xtr, ytr, Xte, yte = data
    Ws, bs = train(Xtr, ytr, 6100 + rep)
    Xt, yt = torch.tensor(Xte, device=DEV), torch.tensor(yte, device=DEV)
    acc0 = accuracy(Ws, bs, Xt, yt)
    Xa = torch.tensor(Xtr[np.random.default_rng(rep).choice(len(Xtr), min(5000, len(Xtr)), replace=False)], device=DEV)
    Wa, ba = align(Ws, bs, Xa)
    print(f"{dataset} rep {rep}: trained {M} models, acc {acc0.mean():.4f} +- {acc0.std():.4f} ({time.time() - t0:.0f}s)", flush=True)

    def add(l, mode, m, K, split, models, acc):
        o = acc0[models]
        rows.append(dict(dataset=dataset, rep=rep, layer=l + 1, mode=mode, m=m, K=K, split=split, n_models=len(models),
                         acc_orig=round(float(o.mean()), 5), acc_q=round(float(acc.mean()), 5),
                         drop=round(float((o - acc).mean()) * 100, 3),
                         bits_per_neuron=16 * K if mode == "subspace" else round(float(np.log2(K)) + 16, 2)))

    for l in range(3):
        for mode, (W_, b_) in (("aligned", (Wa, ba)), ("unaligned", (Ws, bs))):
            U = unit_rows(W_, b_, l)[0]
            for m in MS:
                groups = [[i] for i in range(5)] if m == 1 else [list(range(m))]    # m = 1: five single-model codebooks
                for K in KS:
                    if K > m * H:
                        continue
                    accs, ids = [], []
                    for gi, models in enumerate(groups):
                        C = kmeans(U[models].reshape(-1, U.shape[2]), K, rep * 1000 + K + gi)
                        accs.append(quantized_acc(W_, b_, l, C, models, Xt, yt)); ids += models
                    add(l, mode, m, K, "in", ids, np.concatenate(accs))
            if mode == "aligned":   # generalisation: codebook from the first M-HELD models, applied to the HELD unseen ones
                tr, he = list(range(M - HELD)), list(range(M - HELD, M))
                for K in KS:
                    C = kmeans(U[tr].reshape(-1, U.shape[2]), K, rep * 1000 + K + 77)
                    add(l, mode, M - HELD, K, "held", he, quantized_acc(W_, b_, l, C, he, Xt, yt))
        # baseline: shared weight subspace (K column = r components), aligned models, all M and held-out
        tr, he, allm = list(range(M - HELD)), list(range(M - HELD, M)), list(range(M))
        for r in RS:
            add(l, "subspace", M, r, "in", allm, subspace_acc(Wa, ba, l, allm, allm, r, Xt, yt))
            add(l, "subspace", M - HELD, r, "held", he, subspace_acc(Wa, ba, l, tr, he, r, Xt, yt))
        # control: random unit codebook, all models
        for K in KS:
            g = torch.Generator().manual_seed(rep * 1000 + K + 99)
            C = torch.randn(K, Wa[l].shape[2] + 1, generator=g).to(DEV); C = C / C.norm(dim=1, keepdim=True)
            add(l, "random", M, K, "in", list(range(M)), quantized_acc(Wa, ba, l, C, list(range(M)), Xt, yt))
        print(f"  layer {l + 1} done ({time.time() - t0:.0f}s)", flush=True)
    return rows


def main():
    dataset, reps = sys.argv[1], [int(r) for r in sys.argv[2:]] or [0]
    done = {(r["dataset"], int(r["rep"])) for r in csv.DictReader(open(OUT))} if OUT.is_file() else set()
    data = None
    for rep in reps:
        if (dataset, rep) in done:
            continue
        data = data or load(dataset)
        rows = run(dataset, rep, data)
        new = not OUT.is_file()
        with open(OUT, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
