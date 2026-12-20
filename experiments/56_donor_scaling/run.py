"""Exp 55: CIFAR-10 model zoo reuse vs scratch. See PROTOCOL.md."""
import copy, csv, gc, json, sys, time, warnings, os, platform, subprocess, hashlib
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
compiler_dirs = sorted(
    p for p in HERE.parent.glob("09*")
    if (p / "compiler.py").exists()
)
if not compiler_dirs:
    raise RuntimeError("Experiment 09 compiler.py was not found.")
sys.path.insert(0, str(compiler_dirs[0]))
from compiler import candidates, solve, predict  # noqa: E402

data_dir = os.environ.get("ORIGIN_CIFAR_DIR")
if not data_dir:
    raise RuntimeError("ORIGIN_CIFAR_DIR is missing; set it to the folder containing train.npz and test.npz.")
DATA = Path(data_dir)
for split in ("train", "test"):
    if not (DATA / f"{split}.npz").is_file():
        raise FileNotFoundError(f"Missing {DATA / f'{split}.npz'}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is unavailable. Enable a Kaggle GPU accelerator before running Exp56.")
DEV = "cuda"
SEEDS = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
ANIMAL, MAMMAL4 = {2, 3, 4, 5, 6, 7}, {3, 4, 5, 7}
SUPER = [ANIMAL, MAMMAL4, {0, 8}, {2, 6}]
torch.backends.cudnn.benchmark = True


def load(split):
    d = np.load(DATA / f"{split}.npz")
    return d["x"], d["y"]


xtr, ytr = load("train"); xte, yte = load("test")
if xtr.ndim != 4 or xte.ndim != 4 or xtr.shape[1:] != (32, 32, 3) or xte.shape[1:] != (32, 32, 3):
    raise ValueError(f"Expected CIFAR-10 NHWC images shaped (N, 32, 32, 3); got train={xtr.shape}, test={xte.shape}.")
if len(xtr) != 50000 or len(ytr) != 50000:
    raise ValueError(f"Expected 50,000 CIFAR-10 training images; got x={len(xtr)}, y={len(ytr)}.")
if len(xte) != len(yte) or set(np.unique(ytr)) != set(range(10)) or set(np.unique(yte)) != set(range(10)):
    raise ValueError("CIFAR-10 labels or split sizes are invalid; expected all 10 classes in both splits.")
mean = xtr.reshape(-1, 3).mean(0) / 255; std = xtr.reshape(-1, 3).std(0) / 255
if np.any(std == 0):
    raise ValueError("CIFAR-10 channel standard deviation is zero; cannot normalize images.")


def to_gpu(x):
    t = torch.tensor(x, device=DEV).permute(0, 3, 1, 2).float() / 255
    return (t - torch.tensor(mean, device=DEV).view(1, 3, 1, 1).float()) / torch.tensor(std, device=DEV).view(1, 3, 1, 1).float()


XTR, XTE = to_gpu(xtr), to_gpu(xte)


class BN(nn.BatchNorm2d):
    """Same BatchNorm math; cuDNN BN kernels are ~10x slower than native ones on this GPU/driver."""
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


def train_donor(x, y, out, seed, epochs=6):
    torch.manual_seed(seed)
    net = Net(out).to(DEV); opt = torch.optim.Adam(net.parameters(), 2e-3)
    yt = torch.tensor(y, device=DEV)
    for _ in range(epochs):
        for b in torch.randperm(len(x), device=DEV).split(256):
            lo = net(flip(x[b]))
            loss = F.cross_entropy(lo, yt[b]) if out > 1 else F.binary_cross_entropy_with_logits(lo[:, 0], yt[b].float())
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def respond(bank, x):
    """Same values as before, but written straight into preallocated host arrays,
    one donor and one batch at a time. The old version concatenated every donor's
    features on the GPU first, which needs about twice the memory at 64 donors."""
    widths = [net.head.out_features for net in bank]
    L = np.empty((len(x), sum(widths)), np.float32); Fe = np.empty((len(x), 128 * len(bank)), np.float32)
    col = 0
    for i, net in enumerate(bank):
        i0 = 0
        for b in x.split(2048):
            f = net.body(b); lo = net.head(f).clamp(-12, 12)
            L[i0:i0 + len(b), col:col + widths[i]] = lo.cpu().numpy(); Fe[i0:i0 + len(b), 128 * i:128 * (i + 1)] = f.cpu().numpy()
            i0 += len(b)
        col += widths[i]
    return L, Fe



def _task_key(task):
    kind, classes = task
    cls = tuple(sorted(int(x) for x in classes))
    # A one-class binary super-task is exactly the corresponding OVR task.
    if kind == "super" and len(cls) == 1:
        kind = "ovr"
    return kind, cls


def donor_tasks(seen, rng):
    requested = int(os.environ["ORIGIN_DONORS"])
    if requested not in (16, 32, 64):
        raise ValueError("ORIGIN_DONORS must be 16, 32 or 64.")

    tasks, keys = [], set()

    def add(task):
        key = _task_key(task)
        if key not in keys:
            keys.add(key)
            tasks.append(task)

    for c in seen:
        add(("ovr", {int(c)}))
    for subset in SUPER:
        chosen = subset & set(seen)
        if 1 < len(chosen) < len(seen):
            add(("super", chosen))
    for _ in range(4):
        add(("multi", [int(c) for c in rng.choice(seen, 4, replace=False)]))

    attempts = 0
    while len(tasks) < requested:
        attempts += 1
        if attempts > 10000:
            raise RuntimeError(f"Could only generate {len(tasks)}/{requested} unique donor tasks.")
        if rng.random() < 0.5:
            k = int(rng.integers(2, min(6, len(seen)) + 1))
            chosen = set(int(c) for c in rng.choice(seen, k, replace=False))
            add(("super", chosen))
        else:
            chosen = [int(c) for c in rng.choice(seen, 4, replace=False)]
            add(("multi", chosen))

    assert len({_task_key(t) for t in tasks}) == requested
    return tasks

def build_bank(tasks, x, y, seed, kind):
    bank, meta = [], []
    for i, (t, cls) in enumerate(tasks):
        if t == "multi":
            m = np.isin(y, cls); xs = x[torch.tensor(np.where(m)[0], device=DEV)]
            lab = np.searchsorted(np.sort(cls), y[m]); out = 4
        else:
            xs, lab, out = x, np.isin(y, list(cls)).astype(np.int64), 1
        if kind == "random":
            torch.manual_seed(seed * 100 + i); net = Net(out).to(DEV).eval()
        else:
            net = train_donor(xs, lab, out, seed * 100 + i)
        bank.append(net); meta.append((t, sorted(int(c) for c in cls)))
    return bank, meta


def logcv(x, y, seed):
    m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 3, 7), cv=StratifiedKFold(4, shuffle=True, random_state=seed),
                                                            scoring="roc_auc", max_iter=300))
    return m.fit(x, y)


def train_support(net, xs, ys, steps, lr, head_lr=None, wd=0.0, seed=0):
    torch.manual_seed(seed)
    groups = [{"params": net.body.parameters(), "lr": lr}, {"params": net.head.parameters(), "lr": head_lr or lr}]
    opt = torch.optim.Adam(groups, weight_decay=wd); yt = torch.tensor(ys, device=DEV).float()
    net.train()
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(net(flip(xs))[:, 0], yt)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net


@torch.no_grad()
def score(net, x):
    return torch.cat([net(b)[:, 0] for b in x.split(4096)]).cpu().numpy()


def target_tasks(seen, held, rng):
    A = []
    while len(A) < 6:
        k1, k2 = rng.integers(1, 3, 2); c = rng.choice(seen, k1 + k2, replace=False)
        t = (sorted(c[:k1].tolist()), sorted(c[k1:].tolist()))
        if t not in A and t[::-1] not in A: A.append(t)
    B = [([int(h)], [int(c)]) for h in held for c in rng.choice(seen, 2, replace=False)] + [([int(held[0])], [int(held[1])])]
    return [("A", t) for t in A] + [("B", t) for t in B]


def write_checkpoint(out, rows):
    """Atomically persist completed target-task rows."""
    if not rows:
        return
    tmp = out.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)


def task_done(rows, seed, fam, pos, neg):
    expected = 40  # 2 support sizes x 2 draws x 10 methods
    count = sum(
        int(r["seed"]) == seed and r["family"] == fam
        and r["pos"] == "+".join(map(str, pos))
        and r["neg"] == "+".join(map(str, neg))
        for r in rows
    )
    if count not in (0, expected):
        raise RuntimeError(
            f"Incomplete checkpoint for seed={seed}, task={fam} {pos} vs {neg}: "
            f"found {count}/{expected} rows. Refusing to duplicate or skip it."
        )
    return count == expected


def main():
    donor_count = int(os.environ["ORIGIN_DONORS"])
    if donor_count not in (16, 32, 64):
        raise ValueError("ORIGIN_DONORS must be 16, 32 or 64.")
    gpu_name = torch.cuda.get_device_name(0)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        commit = "unavailable"
    manifest = {
        "pid": os.getpid(), "hostname": platform.node(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_cuda_device": torch.cuda.current_device(), "gpu_name": gpu_name,
        "physical_gpu_index": os.environ.get("ORIGIN_PHYSICAL_GPU_INDEX"),
        "physical_gpu_uuid": os.environ.get("ORIGIN_PHYSICAL_GPU_UUID"),
        "physical_gpu_name": os.environ.get("ORIGIN_PHYSICAL_GPU_NAME"),
        "donor_count": donor_count, "seeds": SEEDS, "git_commit": commit,
        "dataset_path": str(DATA), "train_npz_bytes": (DATA / "train.npz").stat().st_size,
        "test_npz_bytes": (DATA / "test.npz").stat().st_size, "started_unix": time.time(),
    }
    manifest_path = HERE / f"execution_manifest_d{donor_count}{os.environ.get('ORIGIN_OUTPUT_SUFFIX', '')}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("EXECUTION AUDIT:", json.dumps(manifest, sort_keys=True), flush=True)
    suffix = os.environ.get("ORIGIN_OUTPUT_SUFFIX", "")
    out = HERE / f"results_d{donor_count}{suffix}.csv"
    diag_path = HERE / f"donor_diagnostics_d{donor_count}{suffix}.json"
    rows = []
    if out.exists():
        with open(out, newline="") as fh:
            rows = list(csv.DictReader(fh))
        print(f"RESUME: loaded {len(rows)} checkpoint rows", flush=True)
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    for seed in SEEDS:
        # Preserve original [0, 1, 2] sampling mapping across GPU workers.
        seed_idx = seed
        t0 = time.time(); rng = np.random.default_rng(seed)
        held = sorted(rng.choice(10, 2, replace=False).tolist()); seen = [c for c in range(10) if c not in held]
        target_specs = target_tasks(seen, held, np.random.default_rng(1000 + seed))
        if all(task_done(rows, seed, fam, pos, neg) for fam, (pos, neg) in target_specs):
            print(f"seed {seed}: all 11 target tasks already checkpointed; skipping donor rebuild", flush=True)
            continue
        order = rng.permutation(50000); dpool, tpool = order[:30000], order[30000:]
        dpool = dpool[np.isin(ytr[dpool], seen)]
        xd, yd = XTR[torch.tensor(dpool, device=DEV)], ytr[dpool]
        perm = torch.tensor(rng.permutation(1024), device=DEV)
        xd_perm = xd.flatten(2)[:, :, perm].view_as(xd)
        tasks = donor_tasks(seen, rng)
        banks = {"trained": build_bank(tasks, xd, yd, seed, "trained"),
                 "random": build_bank(tasks, xd, yd, seed, "random"),
                 "unrel": build_bank(tasks, xd_perm, yd, seed, "trained")}
        print(f"seed {seed} held {held} banks {time.time()-t0:.0f}s", flush=True)
        # donor diagnostics: own-task AUC on test split (seen classes)
        mte = np.isin(yte, seen); xs_te = XTE[torch.tensor(np.where(mte)[0], device=DEV)]
        dg = {}
        for name, (bank, meta) in banks.items():
            aucs = []
            for net, (t, cls) in zip(bank, meta):
                if t == "multi": continue
                aucs.append(roc_auc_score(np.isin(yte[mte], cls), score(net, xs_te if name != "unrel" else xs_te.flatten(2)[:, :, perm].view_as(xs_te))))
            dg[name] = float(np.median(aucs))
        diag[seed] = {"held": held, "donors": banks["trained"][1], "own_task_test_auc_median": dg, "bank_time_s": time.time() - t0}
        print(seed, dg, flush=True)
        resp = {k: (respond(b[0], XTR), respond(b[0], XTE)) for k, b in banks.items()}
        del xd, xd_perm; torch.cuda.empty_cache()
        # Chunk the compiler's candidate combinations: identical selection (solve keeps the first
        # strict minimum across specs), but peak RAM drops from ~15-20 GB to <1 GB at 64 donors.
        CH = 20000
        specs = [(ids[i:i + CH], terms[i:i + CH]) for ids, terms in candidates(resp["trained"][0][0].shape[1])
                 for i in range(0, len(ids), CH)]
        for task_idx, (fam, (pos, neg)) in enumerate(target_specs):
            if task_done(rows, seed, fam, pos, neg):
                print(f"  seed {seed} {fam} {pos} vs {neg} already checkpointed; skipping", flush=True)
                continue
            q = np.where(np.isin(yte, pos + neg))[0]; yq = np.isin(yte[q], pos).astype(int)
            for n in (32, 128):
                for draw in range(2):
                    ep_seed = seed_idx * 440 + task_idx * 40 + (0 if n == 32 else 20) + draw * 10
                    srng = np.random.default_rng(ep_seed)
                    s = np.concatenate([srng.choice(tpool[np.isin(ytr[tpool], side)], n // 2, replace=False) for side in (pos, neg)])
                    ys = np.isin(ytr[s], pos).astype(int)
                    res = {}
                    Ltr, Ftr = resp["trained"][0]; Lte, Fte = resp["trained"][1]
                    sol = solve(Ltr[s], ys.astype(float), specs); res["compiler"] = predict(Lte[q], sol)
                    res["dense_logit"] = logcv(Ltr[s], ys, ep_seed).decision_function(Lte[q])
                    res["feat_probe"] = logcv(Ftr[s], ys, ep_seed).decision_function(Fte[q])
                    for k, lab in (("random", "rand"), ("unrel", "unrel")):
                        (L1, F1), (L2, F2) = resp[k]
                        res[f"{lab}_dense"] = logcv(L1[s], ys, ep_seed).decision_function(L2[q])
                        res[f"{lab}_probe"] = logcv(F1[s], ys, ep_seed).decision_function(F2[q])
                    sup_auc = np.abs(np.array([roc_auc_score(ys, Ltr[s][:, j]) if Ltr[s][:, j].std() > 0 else 0.5 for j in range(Ltr.shape[1])]) - 0.5)
                    col = int(sup_auc.argmax()); widths = [1 if t != "multi" else 4 for t, _ in banks["trained"][1]]
                    donor = int(np.searchsorted(np.cumsum(widths), col, side="right"))
                    xs_t, xq_t = XTR[torch.tensor(s, device=DEV)], XTE[torch.tensor(q, device=DEV)]
                    net = copy.deepcopy(banks["trained"][0][donor])
                    torch.manual_seed(ep_seed)
                    net.head = nn.Linear(128, 1).to(DEV)
                    res["finetune"] = score(train_support(net, xs_t, ys, 60, 5e-4, 5e-3, seed=ep_seed), xq_t)
                    torch.manual_seed(ep_seed)
                    res["scratch"] = score(train_support(Net(1).to(DEV), xs_t, ys, 150, 2e-3, wd=5e-4, seed=ep_seed), xq_t)
                    px = xtr[s].reshape(n, -1).astype(np.float32) / 255; pq = xte[q].reshape(len(q), -1).astype(np.float32) / 255
                    res["pixel"] = logcv(px, ys, ep_seed).decision_function(pq)
                    for m, p in res.items():
                        rows.append(dict(donor_count=donor_count, seed=seed, family=fam, pos="+".join(map(str, pos)), neg="+".join(map(str, neg)), n=n, draw=draw,
                                         method=m, auc=float(roc_auc_score(yq, p)),
                                         extra=(str(list(sol[0])) if m == "compiler" else str(donor) if m == "finetune" else "")))
            write_checkpoint(out, rows)
            diag_tmp = diag_path.with_suffix(".json.tmp")
            diag_tmp.write_text(json.dumps(diag, indent=1))
            os.replace(diag_tmp, diag_path)
            print(f"  seed {seed} {fam} {pos} vs {neg} checkpointed ({len(rows)} rows) {time.time()-t0:.0f}s", flush=True)
        write_checkpoint(out, rows)
        diag_tmp = diag_path.with_suffix(".json.tmp")
        diag_tmp.write_text(json.dumps(diag, indent=1))
        os.replace(diag_tmp, diag_path)
        print(f"seed {seed} total {time.time()-t0:.0f}s", flush=True)
        del banks, resp, xs_te; gc.collect(); torch.cuda.empty_cache()

    expected_rows = len(SEEDS) * 11 * 40
    keys = [(int(r["seed"]), r["family"], r["pos"], r["neg"], int(r["n"]), int(r["draw"]), r["method"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate result keys detected; refusing to mark run complete.")
    expected = set()
    for seed in SEEDS:
        rr = np.random.default_rng(seed)
        held = sorted(rr.choice(10, 2, replace=False).tolist())
        seen = [c for c in range(10) if c not in held]
        for fam, (pos, neg) in target_tasks(seen, held, np.random.default_rng(1000 + seed)):
            for n in (32, 128):
                for draw in range(2):
                    for method in ("compiler", "dense_logit", "feat_probe", "rand_dense", "rand_probe", "unrel_dense", "unrel_probe", "finetune", "scratch", "pixel"):
                        expected.add((seed, fam, "+".join(map(str, pos)), "+".join(map(str, neg)), n, draw, method))
    missing = expected - set(keys)
    extra = set(keys) - expected
    if len(rows) != expected_rows or missing or extra:
        raise RuntimeError(f"RESULT VALIDATION FAILED: rows={len(rows)}/{expected_rows}, missing={len(missing)}, extra={len(extra)}")
    if set(map(str, SEEDS)) - set(map(str, diag.keys())):
        raise RuntimeError("Donor diagnostics missing one or more requested seeds.")
    print(f"COMPLETE: {len(rows)} rows; unique task/method coverage and diagnostics verified for {donor_count} donors.", flush=True)


if __name__ == "__main__":
    main()
