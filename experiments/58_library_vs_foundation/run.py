"""Exp 58: library of real pretrained models vs one foundation model, few labels.

Steps (each resumable):
  python run.py prep                 download + resize target datasets (CPU)
  python run.py extract PART NPARTS  frozen features for models[PART::NPARTS] (GPU)
  python run.py eval                 linear-probe methods on cached features (CPU)
  python run.py finetune PART NPARTS full fine-tune of the fixed foundation model (GPU)

Env: ORIGIN_WORK (data + features, default /kaggle/working/exp58), ORIGIN_OUTPUT_SUFFIX, ORIGIN_QUICK=1 (tiny smoke run).
"""
import csv, io, json, math, os, sys, time, urllib.request
from pathlib import Path
import numpy as np

QUICK = os.environ.get("ORIGIN_QUICK") == "1"
HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("ORIGIN_WORK", "/kaggle/working/exp58"))
DATA, FEATS = WORK / "data", WORK / "feats"
SUFFIX = os.environ.get("ORIGIN_OUTPUT_SUFFIX", "")
HF = "https://huggingface.co/api/datasets/"

# name: (train/pool parquet urls, test parquet urls, label column)
DATASETS = {
    "dtd": ([HF + "tanganke/dtd/parquet/default/train/0.parquet"], [HF + "tanganke/dtd/parquet/default/test/0.parquet"], "label"),
    "eurosat": ([HF + "tanganke/eurosat/parquet/default/train/0.parquet"], [HF + "tanganke/eurosat/parquet/default/test/0.parquet"], "label"),
    "resisc45": ([HF + "tanganke/resisc45/parquet/default/train/0.parquet"], [HF + "tanganke/resisc45/parquet/default/test/0.parquet"], "label"),
    "gtsrb": ([HF + "tanganke/gtsrb/parquet/default/train/0.parquet"], [HF + "tanganke/gtsrb/parquet/default/test/0.parquet"], "label"),
    "pets": ([HF + "timm/oxford-iiit-pet/parquet/default/train/0.parquet"], [HF + "timm/oxford-iiit-pet/parquet/default/test/0.parquet"], "label"),
    "skin": ([HF + f"marmal88/skin_cancer/parquet/default/validation/{i}.parquet" for i in range(2)],
             [HF + "marmal88/skin_cancer/parquet/default/test/0.parquet"], "dx"),
}
MODELS = [
    "resnet18.a1_in1k", "resnet50.a1_in1k", "resnet50.fb_swsl_ig1b_ft_in1k", "densenet121.tv_in1k",
    "efficientnet_b0.ra_in1k", "efficientnet_b3.ra2_in1k", "mobilenetv3_large_100.ra_in1k", "regnety_032.ra_in1k",
    "convnext_tiny.fb_in1k", "convnext_tiny.fb_in22k", "inception_v3.tv_in1k", "levit_256.fb_dist_in1k",
    "deit_small_patch16_224.fb_in1k", "swin_tiny_patch4_window7_224.ms_in1k", "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "vit_base_patch16_224.augreg2_in21k_ft_in1k", "vit_base_patch16_224.mae", "beitv2_base_patch16_224.in1k_ft_in22k",
    "eva02_small_patch14_224.mim_in22k", "vit_base_patch16_clip_224.openai", "vit_base_patch16_clip_224.laion2b",
    "vit_base_patch16_siglip_224.webli", "vit_small_patch14_dinov2.lvd142m", "vit_base_patch14_dinov2.lvd142m",
]
FOUNDATION = "vit_base_patch14_dinov2.lvd142m"   # the "one big model" baseline, fixed before running
POOL, TEST_CAP, SHOTS, DRAWS = 40, 2000, [5, 10, 25], [0, 1, 2]
FT_STEPS, FT_BS = 300, 32
if QUICK:
    DATASETS = {"eurosat": DATASETS["eurosat"]}
    MODELS = ["resnet18.a1_in1k", "mobilenetv3_large_100.ra_in1k", "vit_small_patch14_dinov2.lvd142m"]
    FOUNDATION = "vit_small_patch14_dinov2.lvd142m"
    POOL, TEST_CAP, SHOTS, DRAWS, FT_STEPS = 10, 200, [5], [0], 10
DS_ID = {d: i for i, d in enumerate(DATASETS)}
FIELDS = ["dataset", "shot", "draw", "method", "models", "n_models", "params_m", "bacc", "acc"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def safe(name):
    return name.replace("/", "_")


# ---------------------------------------------------------------- prep
def read_parquets(urls, label):
    import pyarrow.parquet as pq
    imgs, ys = [], []
    for u in urls:
        log("download", u.split("/datasets/")[1])
        t = pq.read_table(io.BytesIO(urllib.request.urlopen(u, timeout=1800).read()))
        col = next(c for c in t.column_names if t.schema.field(c).type.__str__().startswith("struct"))
        imgs += [d["bytes"] for d in t.column(col).to_pylist()]
        ys += t.column(label).to_pylist()
    return imgs, ys


def to224(b):
    from PIL import Image
    im = Image.open(io.BytesIO(b)).convert("RGB")
    w, h = im.size; s = 224 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size; l, t = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((l, t, l + 224, t + 224)), np.uint8)


def prep():
    DATA.mkdir(parents=True, exist_ok=True)
    for i, (ds, (tr, te, label)) in enumerate(DATASETS.items()):
        out = DATA / f"{ds}.npz"
        if out.is_file():
            log("reusing", out); continue
        rng = np.random.default_rng(1234 + i)
        bi, yi = read_parquets(tr, label)
        bt, yt = read_parquets(te, label)
        classes = sorted(set(yi) | set(yt), key=str)
        cid = {c: k for k, c in enumerate(classes)}
        yi = np.array([cid[c] for c in yi]); yt = np.array([cid[c] for c in yt])
        pool = np.concatenate([rng.permutation(np.flatnonzero(yi == c))[:POOL] for c in range(len(classes))])
        test = rng.permutation(len(yt))[:TEST_CAP]
        xp = np.stack([to224(bi[j]) for j in pool]); xt = np.stack([to224(bt[j]) for j in test])
        np.savez(out, xp=xp, yp=yi[pool], xt=xt, yt=yt[test], classes=np.array([str(c) for c in classes]))
        log(f"saved {ds}: {len(classes)} classes, pool {len(pool)}, test {len(test)}, min pool/class {np.bincount(yi[pool]).min()}")


def load(ds):
    z = np.load(DATA / f"{ds}.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- extract
def make_model(name, num_classes=0):
    import timm
    kw = {"img_size": 224} if "dinov2" in name else {}
    return timm.create_model(name, pretrained=True, num_classes=num_classes, **kw)


def norm_batch(x, size, mean, std):
    import torch, torch.nn.functional as F
    x = x.permute(0, 3, 1, 2).float().div_(255)
    if tuple(x.shape[-2:]) != tuple(size):
        x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    return (x - mean) / std


def extract(part, nparts):
    import torch, timm
    FEATS.mkdir(parents=True, exist_ok=True)
    for name in MODELS[part::nparts]:
        todo = [ds for ds in DATASETS if not (FEATS / ds / f"{safe(name)}.npz").is_file()]
        if not todo:
            continue
        t0 = time.time()
        m = make_model(name).cuda().eval()
        cfg = timm.data.resolve_model_data_config(m)
        size = (224, 224) if "dinov2" in name else cfg["input_size"][1:]   # built at 224; cfg still says 518
        mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1); std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)
        params = sum(p.numel() for p in m.parameters()) / 1e6
        for ds in todo:
            d = load(ds); out = {}
            for key in ("xp", "xt"):
                fs = []
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    for i in range(0, len(d[key]), 128):
                        xb = torch.from_numpy(d[key][i:i + 128]).cuda()
                        fs.append(m(norm_batch(xb, size, mean, std)).float().cpu().numpy())
                out[key] = np.concatenate(fs).astype(np.float16)
            (FEATS / ds).mkdir(parents=True, exist_ok=True)
            np.savez(FEATS / ds / f"{safe(name)}.npz", fp=out["xp"], ft=out["xt"])
        meta = {"params_m": params, "dim": int(out["xp"].shape[1]), "input": list(size), "sec": round(time.time() - t0)}
        (FEATS / f"{safe(name)}.json").write_text(json.dumps(meta))
        log(f"extracted {name}: {meta}")
        del m; torch.cuda.empty_cache()


# ---------------------------------------------------------------- eval
def support(ds, y, shot, draw):
    rng = np.random.default_rng([DS_ID[ds], shot, draw])
    return np.concatenate([rng.choice(np.flatnonzero(y == c), shot, replace=False) for c in range(y.max() + 1)])


def logme(f, y):
    """LogME evidence (You et al. 2021), mean over one-vs-rest targets."""
    f = f.astype(np.float64); n, dim = f.shape
    u, s, _ = np.linalg.svd(f, full_matrices=False); sigma = s ** 2
    ev = []
    for c in range(y.max() + 1):
        t_y = (y == c).astype(np.float64)
        x2 = (u.T @ t_y) ** 2; res_x2 = t_y @ t_y - x2.sum()
        a = b = 1.0
        for _ in range(11):
            t = a / b
            gamma = (sigma / (sigma + t)).sum()
            m2 = (sigma * x2 / (t + sigma) ** 2).sum()
            res2 = (x2 / (1 + sigma / t) ** 2).sum() + res_x2
            a = gamma / (m2 + 1e-5); b = (n - gamma) / (res2 + 1e-5)
            if abs(a / b - t) / t <= 1e-3:
                break
        e = (dim / 2 * math.log(a) + n / 2 * math.log(b) - 0.5 * np.log(a + b * sigma).sum()
             - (dim - len(sigma)) / 2 * math.log(a) - b / 2 * res2 - a / 2 * m2 - n / 2 * math.log(2 * math.pi))
        ev.append(e / n)
    return float(np.mean(ev))


def ridge():
    from sklearn.linear_model import RidgeClassifierCV
    return RidgeClassifierCV(alphas=np.logspace(-3, 3, 7))


def l2(x):
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def scores(y_true, pred):
    from sklearn.metrics import balanced_accuracy_score
    return balanced_accuracy_score(y_true, pred), float((y_true == pred).mean())


def done_keys(path):
    if not path.is_file():
        return set()
    return {(r["dataset"], r["shot"], r["draw"]) for r in csv.DictReader(open(path))}


def append(path, rows):
    new = not path.is_file()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def evaluate():
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    out = HERE / f"results_eval{SUFFIX}.csv"; done = done_keys(out)
    meta = {m: json.loads((FEATS / f"{safe(m)}.json").read_text()) for m in MODELS}
    for ds in DATASETS:
        d = load(ds); yp, yt = d["yp"], d["yt"]
        F = {m: (l2(z["fp"]), l2(z["ft"])) for m in MODELS for z in [np.load(FEATS / ds / f"{safe(m)}.npz")]}
        for shot in SHOTS:
            if np.bincount(yp).min() < shot:
                log(f"skip {ds} shot {shot}: pool too small"); continue
            for draw in DRAWS:
                if (ds, str(shot), str(draw)) in done:
                    continue
                t0 = time.time(); idx = support(ds, yp, shot, draw); ys = yp[idx]
                cv = StratifiedKFold(min(5, shot), shuffle=True, random_state=draw)
                acc, oof_acc, lm, oof, tst = {}, {}, {}, {}, {}
                for m in MODELS:
                    xs, xt = F[m][0][idx], F[m][1]
                    r = ridge().fit(xs, ys); tst[m] = r.decision_function(xt)
                    acc[m] = scores(yt, r.predict(xt))
                    oof[m] = cross_val_predict(ridge(), xs, ys, cv=cv, method="decision_function")
                    oof_acc[m] = scores(ys, oof[m].argmax(1))[0]
                    lm[m] = logme(xs, ys)
                rows = []

                def row(method, models, sc):
                    rows.append(dict(dataset=ds, shot=shot, draw=draw, method=method, models=";".join(models), n_models=len(models),
                                     params_m=round(sum(meta[m]["params_m"] for m in models), 1), bacc=round(sc[0], 5), acc=round(sc[1], 5)))

                def concat(models):
                    r = ridge().fit(np.hstack([F[m][0][idx] for m in models]), ys)
                    return scores(yt, r.predict(np.hstack([F[m][1] for m in models])))

                for m in MODELS:
                    row("single", [m], acc[m])
                best = lambda s: max(MODELS, key=lambda m: s[m])
                top = lambda s, k: sorted(MODELS, key=lambda m: -s[m])[:k]
                row("oracle_single", [best({m: acc[m][0] for m in MODELS})], acc[best({m: acc[m][0] for m in MODELS})])
                row("select_cv", [best(oof_acc)], acc[best(oof_acc)])
                row("select_logme", [best(lm)], acc[best(lm)])
                row("foundation_linear", [FOUNDATION], acc[FOUNDATION])
                k = min(3, len(MODELS))
                row("top3_cv_concat", top(oof_acc, k), concat(top(oof_acc, k)))
                row("top3_logme_concat", top(lm, k), concat(top(lm, k)))
                row("all_concat", MODELS, concat(MODELS))
                meta_r = ridge().fit(np.hstack([oof[m] for m in MODELS]), ys)
                row("stack_all", MODELS, scores(yt, meta_r.predict(np.hstack([tst[m] for m in MODELS]))))
                append(out, rows)
                b = {r["method"]: r["bacc"] for r in rows if r["method"] != "single"}
                log(f"eval {ds} shot {shot} draw {draw}: {len(rows)} rows {time.time() - t0:.0f}s | {b}")
    log("EVAL COMPLETE")


# ---------------------------------------------------------------- finetune
def finetune(part, nparts):
    import torch, torch.nn.functional as Fn, timm
    out = HERE / f"results_ft{SUFFIX}.csv"; done = done_keys(out)
    jobs = [(ds, s, dr) for ds in DATASETS for s in SHOTS for dr in DRAWS][part::nparts]
    for ds, shot, draw in jobs:
        if (ds, str(shot), str(draw)) in done:
            continue
        d = load(ds); yp = d["yp"]
        if np.bincount(yp).min() < shot:
            continue
        t0 = time.time(); idx = support(ds, yp, shot, draw)
        xs = torch.from_numpy(d["xp"][idx]).cuda(); ys = torch.from_numpy(yp[idx]).cuda()
        torch.manual_seed(draw)
        m = make_model(FOUNDATION, num_classes=int(yp.max() + 1)).cuda().train()
        cfg = timm.data.resolve_model_data_config(m); size = (224, 224) if "dinov2" in FOUNDATION else cfg["input_size"][1:]
        mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1); std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)
        head = set(id(p) for p in m.get_classifier().parameters())
        opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in head], "lr": 1e-5},
                                 {"params": [p for p in m.parameters() if id(p) in head], "lr": 1e-3}], weight_decay=0.05)
        warm = max(1, FT_STEPS // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / FT_STEPS)))
        scaler = torch.amp.GradScaler()
        g = torch.Generator(device="cpu").manual_seed(draw)
        for step in range(FT_STEPS):
            b = torch.randint(len(idx), (min(FT_BS, len(idx)),), generator=g).cuda()
            x = xs[b].permute(0, 3, 1, 2).float().div_(255)
            side = int(224 * math.sqrt(0.6 + 0.4 * torch.rand(1, generator=g).item()))
            i, j = torch.randint(0, 225 - side, (2,), generator=g).tolist()
            x = Fn.interpolate(x[:, :, i:i + side, j:j + side], size=size, mode="bilinear", align_corners=False)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = Fn.cross_entropy(m((x - mean) / std), ys[b])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        m.eval(); preds = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(d["xt"]), 128):
                preds.append(m(norm_batch(torch.from_numpy(d["xt"][i:i + 128]).cuda(), size, mean, std)).argmax(1).cpu().numpy())
        sc = scores(d["yt"], np.concatenate(preds))
        params = sum(p.numel() for p in m.parameters()) / 1e6
        append(out, [dict(dataset=ds, shot=shot, draw=draw, method="foundation_finetune", models=FOUNDATION, n_models=1,
                          params_m=round(params, 1), bacc=round(sc[0], 5), acc=round(sc[1], 5))])
        log(f"finetune {ds} shot {shot} draw {draw}: bacc {sc[0]:.4f} loss {loss.item():.3f} {time.time() - t0:.0f}s")
        del m, opt; torch.cuda.empty_cache()
    log("FINETUNE COMPLETE")


if __name__ == "__main__":
    cmd, args = sys.argv[1], list(map(int, sys.argv[2:]))
    {"prep": prep, "extract": extract, "eval": evaluate, "finetune": finetune}[cmd](*args)
