"""ORIGIN pilot core: tasks, batched target MLPs, weight codec, permutation alignment.

Target net: 16 -> 32 -> 32 -> 1, ReLU, biases (1,633 params). Many nets are trained
at once with batched matmuls so a whole zoo fits one GPU call.
"""
import math
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

D_IN, H, D_OUT = 16, 32, 1
SHAPES = [("W1", (H, D_IN)), ("b1", (H,)), ("W2", (H, H)), ("b2", (H,)), ("W3", (D_OUT, H)), ("b3", (D_OUT,))]
NPARAM = sum(math.prod(s) for _, s in SHAPES)  # 1633
FAMILIES = ["target", "aux_targetlike", "aux_grid", "aux_seq", "aux_periodic"]

# ---------------------------------------------------------------- tasks
def _tl(x, i):  # "sin/cos mixture" building blocks on 4 input coords starting at i
    return torch.sin(2 * x[:, i] + x[:, i + 1]) + 0.3 * x[:, i + 2] * x[:, i + 3]

def _tl2(x, i):
    return torch.cos(x[:, i] - 2 * x[:, i + 1]) + 0.3 * x[:, i + 2] * x[:, i + 3]

def task_fn(family, p, x):
    """Deterministic task function. p = conditioning scalar (mixture coeff / freq)."""
    if family == "target":            # f_a = a f1 + (1-a) f2
        return p * _tl(x, 0) + (1 - p) * _tl2(x, 4)
    if family == "aux_targetlike":    # same functional form, disjoint input coords
        return p * _tl(x, 8) + (1 - p) * _tl2(x, 12)
    if family == "aux_grid":          # 4x4 grid: horizontal vs vertical neighbour products
        g = x.view(-1, 4, 4)
        hz = (g[:, :, :-1] * g[:, :, 1:]).sum((1, 2)) / 2
        vt = (g[:, :-1, :] * g[:, 1:, :]).sum((1, 2)) / 2
        return p * hz + (1 - p) * vt
    if family == "aux_seq":           # ordered sequence, local differences
        d = x[:, 1:] - x[:, :-1]
        return p * (d[:, ::2] ** 2).sum(1) / 4 - p + (1 - p) * torch.sin(3 * d[:, 1::2]).sum(1) / 2
    if family == "aux_periodic":      # periodic signal, frequency set by p
        s = x[:, :8].mean(1) * 3
        return torch.sin((1 + 3 * p) * s)
    raise ValueError(family)

def make_x(n, seed, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, D_IN, generator=g) * 2 - 1).to(device)

# fixed data streams (seeds recorded here; shared by all experiments)
SEED_TRAIN, SEED_VAL, SEED_TEST = 1001, 2002, 3003

# ---------------------------------------------------------------- batched MLP
def init_params(m, seed, device):
    """PyTorch-default (Kaiming-uniform) init for m independent nets -> flat (m, NPARAM)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for name, shp in SHAPES:
        fan_in = shp[-1] if name.startswith("W") else {"b1": D_IN, "b2": H, "b3": H}[name]
        bound = 1 / math.sqrt(fan_in)
        out.append((torch.rand(m, math.prod(shp), generator=g) * 2 - 1) * bound)
    return torch.cat(out, 1).to(device)

def unflatten(w):
    """(m, NPARAM) -> dict of batched tensors (views)."""
    out, i = {}, 0
    for name, shp in SHAPES:
        n = math.prod(shp)
        out[name] = w[:, i:i + n].reshape(w.shape[0], *shp)
        i += n
    assert i == w.shape[1] == NPARAM, (i, w.shape)
    return out

def flatten(p):
    return torch.cat([p[n].reshape(p[n].shape[0], -1) for n, _ in SHAPES], 1)

def forward(w, x):
    """w: (m, NPARAM); x: (n, 16) shared -> (m, n)."""
    p = unflatten(w)
    h = torch.relu(torch.einsum("mhi,ni->mnh", p["W1"], x) + p["b1"][:, None])
    h = torch.relu(torch.einsum("mjh,mnh->mnj", p["W2"], h) + p["b2"][:, None])
    return (torch.einsum("moj,mnj->mno", p["W3"], h) + p["b3"][:, None])[..., 0]

def train_nets(families, ps, seed, device, n_train=2048, epochs=100, bs=128, lr=1e-3):
    """Train len(ps) independent nets (own init each) on their own task. Returns (m, NPARAM)."""
    x = make_x(n_train, SEED_TRAIN, device)
    y = torch.stack([task_fn(f, p, x) for f, p in zip(families, ps)])  # (m, n)
    w = init_params(len(ps), seed, device).requires_grad_(True)
    opt = torch.optim.Adam([w], lr=lr)
    g = torch.Generator().manual_seed(seed + 7)
    for _ in range(epochs):
        perm = torch.randperm(n_train, generator=g).to(device)
        for i in range(0, n_train, bs):
            idx = perm[i:i + bs]
            # sum over models: each model's grad depends only on its own loss
            loss = ((forward(w, x[idx]) - y[:, idx]) ** 2).mean(1).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return w.detach()

@torch.inference_mode()
def nmse(w, family, p, x):
    """Per-model NMSE = MSE / Var(y) on probe x. w: (m, NPARAM)."""
    y = task_fn(family, p, x)
    pred = forward(w, x)
    return (((pred - y) ** 2).mean(1) / y.var()).cpu()

# ---------------------------------------------------------------- symmetry / alignment
def permute(w, p1, p2):
    """Apply hidden-unit permutations (function-preserving). w: (NPARAM,), p1/p2 index arrays."""
    q = unflatten(w[None])
    q = {k: v[0] for k, v in q.items()}
    W1, b1, W2, b2, W3, b3 = (q[k] for k in ["W1", "b1", "W2", "b2", "W3", "b3"])
    W1, b1, W2 = W1[p1], b1[p1], W2[:, p1]
    W2, b2, W3 = W2[p2], b2[p2], W3[:, p2]
    return flatten({k: v[None] for k, v in dict(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3).items()})[0]

def match(ref, w, iters=30):
    """Weight matching (Ainsworth et al. 2022 style coordinate descent) of w onto ref."""
    a = {k: v[0].double().cpu().numpy() for k, v in unflatten(ref[None]).items()}
    b = {k: v[0].double().cpu().numpy() for k, v in unflatten(w[None]).items()}
    p1, p2 = np.arange(H), np.arange(H)
    for _ in range(iters):
        old = (p1.copy(), p2.copy())
        S1 = a["W1"] @ b["W1"].T + np.outer(a["b1"], b["b1"]) + a["W2"].T @ b["W2"][p2]
        p1 = linear_sum_assignment(-S1)[1]
        S2 = a["W2"] @ b["W2"][:, p1].T + np.outer(a["b2"], b["b2"]) + a["W3"].T @ b["W3"]
        p2 = linear_sum_assignment(-S2)[1]
        if (old[0] == p1).all() and (old[1] == p2).all():
            break
    return permute(w, torch.as_tensor(p1, device=w.device), torch.as_tensor(p2, device=w.device))

def align_all(ref, ws):
    return torch.stack([match(ref, w) for w in ws])

def barycenter(ws, rounds=3):
    """Training-only alignment reference: iterate align-to-mean."""
    ref = ws[0]
    for _ in range(rounds):
        ref = align_all(ref, ws).mean(0)
    return ref
