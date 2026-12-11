"""ORIGIN-Vision-mini: zero-update generation of object-detection heads for unseen colour x shape combos.

Synthetic 32x32 scenes (2-4 objects: {circle, square, triangle} x {red, green, blue}).
Frozen shared CNN backbone (trained ONLY on training combos) -> 8x8x32 feature map.
Task head = 1x1 conv 32->16 ReLU ->1: per-cell "target object centre here" logit (CenterNet-style).
Image-level presence = max cell logit > 0.  545 params per head.

Combos: train = off-diagonal 6, test = diagonal (red,circle),(green,square),(blue,triangle) - every colour and
shape is seen in training, only the pairing is new.
Aux (arm B) = attribute heads: "any red object", "any triangle" (6 tasks).  H1: do they help generate test heads?
Usage: python vision.py [--seeds 5] [--quick]
"""
import argparse, csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from origin.gen import train_generator

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--reg-steps", type=int, default=3000)
ap.add_argument("--diff-steps", type=int, default=8000)
ap.add_argument("--samples", type=int, default=10)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--zoo", type=int, default=0, help="zoo seed: new images, backbone, heads, held-out combos")
ap.add_argument("--head", default="mlp", choices=["mlp", "linear"])
ap.add_argument("--kinds", default="reg,diffx0")
ap.add_argument("--arms", default="")
ap.add_argument("--out", default="results_vision")
args = ap.parse_args()
if args.quick:
    args.seeds, args.reg_steps, args.diff_steps, args.samples = 2, 300, 600, 4
dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = args.out; os.makedirs(OUT, exist_ok=True)
ZS = 1000 * args.zoo
LOG = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
log(f"\n=== vision run zoo={args.zoo} head={args.head} {time.ctime()} {dev} args={vars(args)}")

COLORS = torch.tensor([[1., .15, .15], [.15, 1., .15], [.2, .35, 1.]])  # red, green, blue
CN, SN = ["red", "green", "blue"], ["circle", "square", "triangle"]
import itertools; _perm = list(itertools.permutations(range(3)))[args.zoo % 6]  # zoo 0 = original diagonal
TEST = [(c, _perm[c]) for c in range(3)]  # a Latin transversal: every colour and shape still seen in training
TRAIN = [(c, s) for c in range(3) for s in range(3) if (c, s) not in TEST]
G = 8  # grid

# ------------------------------------------------------------------ data
def scenes(n, seed):
    """Render n scenes. Returns images (n,3,32,32) and object table (n,4,[present,color,shape,cx,cy])."""
    g = torch.Generator().manual_seed(seed)
    k = torch.randint(2, 5, (n,), generator=g)
    obj = torch.zeros(n, 4, 5)
    img = torch.full((n, 3, 32, 32), 0.05) + 0.03 * torch.rand(n, 3, 32, 32, generator=g)
    yy, xx = torch.meshgrid(torch.arange(32.) + .5, torch.arange(32.) + .5, indexing="ij")
    for j in range(4):
        pres = (j < k).float()
        col = torch.randint(0, 3, (n,), generator=g); shp = torch.randint(0, 3, (n,), generator=g)
        r = 3.5 + 2.5 * torch.rand(n, generator=g)
        cx = r + (32 - 2 * r) * torch.rand(n, generator=g); cy = r + (32 - 2 * r) * torch.rand(n, generator=g)
        dx, dy = xx - cx[:, None, None], yy - cy[:, None, None]; R = r[:, None, None]
        circ = dx ** 2 + dy ** 2 < R ** 2
        sq = (dx.abs() < .8 * R) & (dy.abs() < .8 * R)
        tri = (dy < .8 * R) & (dy > -R) & (dx.abs() < (dy + R) * .55)
        m = torch.where(shp[:, None, None] == 0, circ, torch.where(shp[:, None, None] == 1, sq, tri)) & (pres[:, None, None] > 0)
        c = COLORS[col] * (0.85 + 0.15 * torch.rand(n, 1, generator=g))
        img = torch.where(m[:, None], c[:, :, None, None], img)
        obj[:, j] = torch.stack([pres, col.float(), shp.float(), cx, cy], 1)
    return img, obj

def labels(obj, color=None, shape=None):
    """(n, 8, 8) cell targets: 1 where centre of an object matching (color, shape) lies; None = any."""
    n = obj.shape[0]; t = torch.zeros(n, G, G)
    for j in range(4):
        ok = obj[:, j, 0] > 0
        if color is not None: ok &= obj[:, j, 1] == color
        if shape is not None: ok &= obj[:, j, 2] == shape
        gx = (obj[:, j, 3] / 4).long().clamp(0, G - 1); gy = (obj[:, j, 4] / 4).long().clamp(0, G - 1)
        t[ok, gy[ok], gx[ok]] = 1
    return t

Xtr, Otr = scenes(4096, 11 + ZS); Xte, Ote = scenes(2048, 22 + ZS); Xbb, Obb = scenes(4096, 33 + ZS)
TASKS = {f"{CN[c]}_{SN[s]}": (c, s) for c in range(3) for s in range(3)}
TASKS.update({f"{CN[c]}_any": (c, None) for c in range(3)}); TASKS.update({f"any_{SN[s]}": (None, s) for s in range(3)})
def desc(c, s):  # descriptor only: colour one-hot (3) + shape one-hot (3); zero block = "any"
    v = torch.zeros(6)
    if c is not None: v[c] = 1
    if s is not None: v[3 + s] = 1
    return v

# ------------------------------------------------------------------ backbone (train combos only)
class Backbone(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
                            nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
    def forward(s, x): return s.f(x)

bb_path = f"{OUT}/backbone.pt"
torch.manual_seed(args.zoo)
bb = Backbone().to(dev)
if os.path.exists(bb_path):
    bb.load_state_dict(torch.load(bb_path))
else:
    heads = nn.Conv2d(32, len(TRAIN), 1).to(dev)
    Ybb = torch.stack([labels(Obb, c, s) for c, s in TRAIN], 1).to(dev)
    opt = torch.optim.Adam(list(bb.parameters()) + list(heads.parameters()), 1e-3)
    X = Xbb.to(dev)
    for ep in range(40):
        for i in torch.randperm(len(X)).split(128):
            loss = F.binary_cross_entropy_with_logits(heads(bb(X[i])), Ybb[i], pos_weight=torch.tensor(20., device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
    torch.save(bb.state_dict(), bb_path)
bb.eval()
with torch.no_grad():
    Ftr = torch.cat([bb(x) for x in Xtr.to(dev).split(512)]); Fte = torch.cat([bb(x) for x in Xte.to(dev).split(512)])

# ------------------------------------------------------------------ batched heads
H = 16; SH = [("W1", (H, 32)), ("b1", (H,)), ("w2", (H,)), ("b2", (1,))]; NP = 32 * H + 2 * H + 1
if args.head == "linear": H = 0; SH = [("w", (32,)), ("b", (1,))]; NP = 33
def unflat(w):
    out, i = {}, 0
    for k, s in SH:
        n = int(np.prod(s)); out[k] = w[:, i:i + n].reshape(w.shape[0], *s); i += n
    return out
def head_fwd(w, Fm):  # w (m,NP), Fm (n,32,8,8) -> logits (m,n,8,8)
    p = unflat(w)
    if args.head == "linear": return torch.einsum("mc,ncyx->mnyx", p["w"], Fm) + p["b"][:, :, None, None]
    h = torch.relu(torch.einsum("mhc,ncyx->mnhyx", p["W1"], Fm) + p["b1"][:, None, :, None, None])
    return torch.einsum("mh,mnhyx->mnyx", p["w2"], h) + p["b2"][:, :, None, None]

def train_heads(task_list, seed, epochs=30, bs=256):
    Y = torch.stack([labels(Otr, *TASKS[t]) for t in task_list]).to(dev)  # (m,n,8,8)
    g = torch.Generator().manual_seed(seed)
    if args.head == "linear":
        w = ((torch.rand(len(task_list), NP, generator=g) * 2 - 1) / np.sqrt(32)).to(dev).requires_grad_(True)
    else:
        w = torch.cat([(torch.rand(len(task_list), 32 * H, generator=g) * 2 - 1) / np.sqrt(32),
                       (torch.rand(len(task_list), H, generator=g) * 2 - 1) / np.sqrt(32),
                       (torch.rand(len(task_list), H + 1, generator=g) * 2 - 1) / np.sqrt(H)], 1).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([w], 3e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(Ftr), generator=g).split(bs):
            i = i.to(dev)
            loss = F.binary_cross_entropy_with_logits(head_fwd(w, Ftr[i]), Y[:, i], pos_weight=torch.tensor(20., device=dev), reduction="none").mean((1, 2, 3)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return w.detach()

@torch.inference_mode()
def evaluate(w, task):
    """Returns (presence error = 1 - balanced accuracy, localisation accuracy on positives) per head."""
    Y = labels(Ote, *TASKS[task]).to(dev)
    out = torch.cat([head_fwd(w, f) for f in Fte.split(512)], 1)  # (m,n,8,8)
    assert torch.isfinite(out).all()
    pos = Y.flatten(1).amax(1) > 0
    pred = out.flatten(2).amax(2) > 0
    bal = 0.5 * (pred[:, pos].float().mean(1) + (~pred[:, ~pos]).float().mean(1))
    am = out.flatten(2).argmax(2)  # (m,n)
    loc = Y.flatten(1)[pos].gather(1, am[:, pos].T).T.mean(1)
    return (1 - bal).cpu().numpy(), loc.cpu().numpy()

# ------------------------------------------------------------------ zoo of heads
zoo_path = f"{OUT}/zoo.pt"
if os.path.exists(zoo_path):
    Z = torch.load(zoo_path)
else:
    t0 = time.time()
    names = list(TASKS)
    Z = {"names": names, "main": train_heads(names * 8, 100 + ZS), "extra": train_heads([f"{CN[c]}_{SN[s]}" for c, s in TRAIN] * 8, 200 + ZS)}
    Z["time"] = time.time() - t0
    torch.save(Z, zoo_path)
log(f"head zoo ready ({Z['time']:.1f}s to train)")
names = Z["names"] * 8
def pick(W, nm, keep):
    idx = [i for i, n in enumerate(nm) if n in keep]
    return W[idx], [nm[i] for i in idx]
train_n = [f"{CN[c]}_{SN[s]}" for c, s in TRAIN]; test_n = [f"{CN[c]}_{SN[s]}" for c, s in TEST]
attr_n = [n for n in TASKS if "any" in n]
Wt, nt = pick(Z["main"], names, train_n); Wr, nr = pick(Z["main"], names, test_n); Wa, na = pick(Z["main"], names, attr_n)
We, ne = Z["extra"], train_n * 8
for t in train_n + test_n + attr_n:
    e, l = evaluate(pick(Z["main"], names, [t])[0], t)
    log(f"  zoo quality {t:15s} err {e.mean():.3f}  loc {l.mean():.3f}")

# ------------------------------------------------------------------ alignment (hidden-unit permutation), standardisation
def unit_feats(w):
    p = unflat(w); return torch.cat([p["W1"], p["b1"][..., None], p["w2"][..., None]], 2)  # (m,H,34)
def permute(w, perm):
    p = unflat(w[None]); q = {k: v[0] for k, v in p.items()}
    return torch.cat([q["W1"][perm].flatten(), q["b1"][perm], q["w2"][perm], q["b2"]])
def align(ref, W):
    if args.head == "linear": return W.clone()  # no hidden units: no permutation symmetry
    rf = unit_feats(ref[None])[0].cpu().numpy(); out = []
    for w in W:
        f = unit_feats(w[None])[0].cpu().numpy()
        out.append(permute(w, torch.as_tensor(linear_sum_assignment(-(rf @ f.T))[1], device=w.device)))
    return torch.stack(out)
ref = Wt[0]
for _ in range(3): ref = align(ref, Wt).mean(0)
At, Ae, Aa, Ar = (align(ref, W) for W in (Wt, We, Wa, Wr))
g0 = torch.Generator().manual_seed(5)
def shuffle(W):
    out = W.clone(); i = 0
    for _, s in SH:
        n = int(np.prod(s))
        for m in range(len(out)): out[m, i:i + n] = out[m, i:i + n][torch.randperm(n, generator=g0).to(W.device)]
        i += n
    return out
As = align(ref, shuffle(Wa))
Arand = align(ref, train_heads(attr_n * 8, 999 + ZS, epochs=0))  # untrained heads, same init law
mu, sd = At.mean(0), At.std(0).clamp_min(1e-3)
std = lambda w: (w - mu) / sd; unstd = lambda z: z * sd + mu
D = lambda nm: torch.stack([desc(*TASKS[n]) for n in nm]).to(dev)
perm_na = [na[(i + 1) % len(na)] for i in range(len(na))]  # each attr head gets another attr's descriptor
tz, tc = std(At), D(nt)
arms = {"A1": (tz, tc, 0.), "A2": (tz, tc, 1.), "B": (std(Aa), D(na), 1.), "C_shuf": (std(As), D(na), 1.),
        "C_rand": (std(Arand), D(na), 1.), "C_perm": (std(Aa), D(perm_na), 1.), "D": (std(Ae), D(ne), 1.)}

rows = []
def rec(method, arm, seed, task, w):
    e, l = evaluate(w, task)
    for k in range(len(e)): rows.append(dict(method=method, arm=arm, seed=seed, task=task, sample=k, err=float(e[k]), loc=float(l[k])))
def save():
    with open(f"{OUT}/metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

# ------------------------------------------------------------------ baselines
by = lambda A, nm, t: A[[i for i, n in enumerate(nm) if n == t]]
for (c, s), t in zip(TEST, test_n):
    rec("ref_conventional", "-", 0, t, by(Wr, nr, t))
    rec("random_init", "-", 0, t, Arand[:8])
    near = [f"{CN[a]}_{SN[b]}" for a, b in TRAIN if (a == c) + (b == s) == 1]
    rec("nearest_train_combo", "-", 0, t, torch.cat([by(Wt, nt, n) for n in near]))
    # task arithmetic on aligned weights: (c,s) ~ (c,j) + (k,s) - (k,j), all three training combos
    ana = []
    for j in range(3):
        for k in range(3):
            if j != s and k != c and (c, j) in TRAIN and (k, s) in TRAIN and (k, j) in TRAIN:
                ana.append(by(At, nt, f"{CN[c]}_{SN[j]}") + by(At, nt, f"{CN[k]}_{SN[s]}") - by(At, nt, f"{CN[k]}_{SN[j]}"))
    rec("task_arithmetic", "-", 0, t, torch.cat(ana))
    rec("aligned_mean_of_neighbours", "-", 0, t, torch.stack([by(At, nt, n).mean(0) for n in near]).mean(0, keepdim=True))
    # widened block-AND (uses aux attribute heads; 32 hidden units, NOT the target architecture)
    ca, sa = by(Wa, na, f"{CN[c]}_any"), by(Wa, na, f"any_{SN[s]}")
    Fw = lambda Fm: head_fwd(ca, Fm) + head_fwd(sa, Fm)
    Y = labels(Ote, c, s).to(dev); out = torch.cat([Fw(f) for f in Fte.split(512)], 1)
    pos = Y.flatten(1).amax(1) > 0; pred = out.flatten(2).amax(2) > 0
    bal = 0.5 * (pred[:, pos].float().mean(1) + (~pred[:, ~pos]).float().mean(1))
    loc = Y.flatten(1)[pos].gather(1, out.flatten(2).argmax(2)[:, pos].T).T.mean(1)
    for k in range(len(bal)): rows.append(dict(method="block_AND_sum_of_attribute_heads", arm="B-data", seed=0, task=t, sample=k, err=float(1 - bal[k]), loc=float(loc[k])))
save()

# ------------------------------------------------------------------ generators
meta = {}
nn_scale = torch.cdist(tz, tz).fill_diagonal_(float("inf")).min(1).values.median().item()
novel = []
# ridge baselines (added after zoo-0 run, fixed lambda=1, no tuning): standardised aligned weights ~ [descriptor, 1]
def ridge_fit(Z_, C_, lam=1.0):
    X = torch.cat([C_, torch.ones(len(C_), 1, device=dev)], 1)
    return torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], device=dev), X.T @ Z_)
for nm_, (Zr, Cr) in {"ridge_target": (tz, tc), "ridge_target+attr": (torch.cat([tz, std(Aa)]), torch.cat([tc, D(na)]))}.items():
    Wrg = ridge_fit(Zr, Cr)
    for t in test_n:
        x = torch.cat([D([t]), torch.ones(1, 1, device=dev)], 1)
        rec(nm_, "-", 0, t, unstd(x @ Wrg))
save()
for kind, steps in [(k, {"reg": args.reg_steps, "diffx0": args.diff_steps}[k]) for k in args.kinds.split(",") if k]:
    for arm, (az, ac, wa) in [(k, v) for k, v in arms.items() if not args.arms or k in args.arms.split(",")]:
        for seed in range(args.seeds):
            t0 = time.time()
            Gn = train_generator(kind, tz, tc, az, ac, wa, steps, seed, dev)
            tt = time.time() - t0
            n = 1 if kind == "reg" else args.samples
            gen = torch.Generator(device=dev).manual_seed(1000 + seed)
            for t in test_n:
                z = Gn.sample(D([t] * n), gen)
                rec(f"gen_{kind}", arm, seed, t, unstd(z))
                d = (torch.cdist(z, tz).min(1).values / nn_scale).cpu().numpy()
                novel += [dict(kind=kind, arm=arm, seed=seed, task=t, ratio=float(x)) for x in d]
            meta[f"{kind}/{arm}/{seed}"] = dict(train_s=tt, params=Gn.nparams())
            save()
            log(f"{kind:6s} {arm:6s} seed{seed} {tt:5.1f}s  err " + " ".join(f"{r['task']}:{r['err']:.3f}" for r in rows[-3 * n::n]))
json.dump(dict(args=vars(args), meta=meta, novelty=novel, nn_scale=nn_scale, zoo_time=Z["time"], nparam=NP), open(f"{OUT}/results.json", "w"), indent=1)
log("done.")
