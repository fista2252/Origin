"""Exp 59: is the Exp 58 library win just a weak baseline? Fine-tune the models the library itself selects.

For every Exp 58 episode (6 datasets x 5/10/25 shots x 3 draws) the library chose 3 models by support-set CV
(top3_cv_concat). Here each of those 3 models is fully fine-tuned on the same support set with the Exp 58 recipe.
  ft_selected       = fine-tuned CV-selected model (rank 0)       -> 1 model at inference
  ft_top3_ensemble  = mean softmax of the 3 fine-tuned models     -> same 3 models at inference as the library
Library rows are reused from experiments/58_library_vs_foundation/results.csv (deterministic, same data and episodes).
Integrity check: before fine-tuning, each job re-scores the frozen linear probe and compares it with the Exp 58 'single' row.

  python run.py prep                  identical to Exp 58 prep (same seeds -> same pools and test sets)
  python run.py finetune PART NPARTS  fine-tune jobs[PART::NPARTS] (GPU)
  python run.py combine               build ft_selected / ft_top3_ensemble rows from saved test probabilities
Env: ORIGIN_WORK (default /kaggle/working/exp58), ORIGIN_OUTPUT_SUFFIX.
"""
import csv, importlib.util, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
E58 = HERE.parent / "58_library_vs_foundation"
spec = importlib.util.spec_from_file_location("r58", E58 / "run.py"); r58 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r58)
PROBS = r58.WORK / "exp59_probs"
FIELDS = ["dataset", "shot", "draw", "rank", "model", "params_m", "bacc", "acc", "lin_bacc", "e58_lin_bacc", "train_sec"]
CFIELDS = ["dataset", "shot", "draw", "method", "models", "n_models", "params_m", "bacc", "acc"]


def e58_rows():
    return list(csv.DictReader(open(E58 / "results.csv")))


def jobs():
    out = []
    for r in e58_rows():
        if r["method"] == "top3_cv_concat":
            out += [(r["dataset"], int(r["shot"]), int(r["draw"]), k, m) for k, m in enumerate(r["models"].split(";"))]
    return sorted(out, key=lambda j: (j[4], j[0], j[1], j[2]))   # group by model so each GPU reuses its HF cache


def single_bacc():
    return {(r["dataset"], r["shot"], r["draw"], r["models"]): float(r["bacc"]) for r in e58_rows() if r["method"] == "single"}


def key(ds, shot, draw, m):
    return f"{ds}_{shot}_{draw}_{r58.safe(m)}"


def finetune(part, nparts):
    import torch, torch.nn.functional as Fn, timm
    out = HERE / f"results_ft{r58.SUFFIX}.csv"
    done = {(r["dataset"], r["shot"], r["draw"], r["model"]) for r in csv.DictReader(open(out))} if out.is_file() else set()
    PROBS.mkdir(parents=True, exist_ok=True); ref = single_bacc()
    for ds, shot, draw, rank, name in jobs()[part::nparts]:
        if (ds, str(shot), str(draw), name) in done:
            continue
        t0 = time.time(); d = r58.load(ds); yp = d["yp"]; idx = r58.support(ds, yp, shot, draw)
        xs = torch.from_numpy(d["xp"][idx]).cuda(); ys = torch.from_numpy(yp[idx]).cuda()
        torch.manual_seed(draw)
        m = r58.make_model(name, num_classes=int(yp.max() + 1)).cuda()
        cfg = timm.data.resolve_model_data_config(m); size = (224, 224) if "dinov2" in name else cfg["input_size"][1:]
        mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1); std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)

        # integrity check: frozen linear probe, exactly as Exp 58 scored it
        m.eval()
        def feats(x):
            fs = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for i in range(0, len(x), 128):
                    z = m.forward_features(r58.norm_batch(torch.from_numpy(x[i:i + 128]).cuda(), size, mean, std))
                    fs.append(m.forward_head(z, pre_logits=True).float().cpu().numpy())
            return r58.l2(np.concatenate(fs).astype(np.float16))
        lin = r58.ridge().fit(feats(d["xp"][idx]), yp[idx])
        lin_bacc = r58.scores(d["yt"], lin.predict(feats(d["xt"])))[0]

        # fine-tune: Exp 58 recipe (AdamW, lr 1e-5 backbone / 1e-3 head, 300 steps, batch 32, random-resized crop, AMP)
        m.train(); t1 = time.time()
        c = m.get_classifier(); c = c if isinstance(c, (tuple, list)) else [c]
        head = set(id(p) for mod in c for p in mod.parameters())
        opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in head], "lr": 1e-5},
                                 {"params": [p for p in m.parameters() if id(p) in head], "lr": 1e-3}], weight_decay=0.05)
        warm = max(1, r58.FT_STEPS // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / r58.FT_STEPS)))
        scaler = torch.amp.GradScaler(); g = torch.Generator(device="cpu").manual_seed(draw)
        for step in range(r58.FT_STEPS):
            b = torch.randint(len(idx), (min(r58.FT_BS, len(idx)),), generator=g).cuda()
            x = xs[b].permute(0, 3, 1, 2).float().div_(255)
            side = int(224 * math.sqrt(0.6 + 0.4 * torch.rand(1, generator=g).item()))
            i, j = torch.randint(0, 225 - side, (2,), generator=g).tolist()
            x = Fn.interpolate(x[:, :, i:i + side, j:j + side], size=size, mode="bilinear", align_corners=False)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = Fn.cross_entropy(m((x - mean) / std), ys[b])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        train_sec = time.time() - t1
        m.eval(); P = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(d["xt"]), 128):
                P.append(m(r58.norm_batch(torch.from_numpy(d["xt"][i:i + 128]).cuda(), size, mean, std)).float().softmax(1).cpu().numpy())
        P = np.concatenate(P); np.save(PROBS / f"{key(ds, shot, draw, name)}.npy", P.astype(np.float16))
        sc = r58.scores(d["yt"], P.argmax(1))
        e58 = ref.get((ds, str(shot), str(draw), name), float("nan"))
        row = dict(dataset=ds, shot=shot, draw=draw, rank=rank, model=name, params_m=round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
                   bacc=round(sc[0], 5), acc=round(sc[1], 5), lin_bacc=round(lin_bacc, 5), e58_lin_bacc=e58, train_sec=round(train_sec))
        new = not out.is_file()
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        r58.log(f"ft {ds} s{shot} d{draw} r{rank} {name}: bacc {sc[0]:.4f} (linear {lin_bacc:.4f}, exp58 {e58:.4f}) loss {loss.item():.3f} {time.time() - t0:.0f}s")
        del m, opt; torch.cuda.empty_cache()
    r58.log("FINETUNE COMPLETE")


def combine():
    rows, miss = [], 0
    for r in e58_rows():
        if r["method"] != "top3_cv_concat":
            continue
        ds, shot, draw, models = r["dataset"], r["shot"], r["draw"], r["models"].split(";")
        files = [PROBS / f"{key(ds, shot, draw, m)}.npy" for m in models]
        if not all(f.is_file() for f in files):
            miss += 1; continue
        yt = r58.load(ds)["yt"]; P = [np.load(f).astype(np.float32) for f in files]
        meta = {m: float(x["params_m"]) for x in e58_rows() if x["method"] == "single" and x["dataset"] == ds for m in [x["models"]]}
        for method, ms, p in (("ft_selected", models[:1], P[0]), ("ft_top3_ensemble", models, sum(P) / 3)):
            sc = r58.scores(yt, p.argmax(1))
            rows.append(dict(dataset=ds, shot=shot, draw=draw, method=method, models=";".join(ms), n_models=len(ms),
                             params_m=round(sum(meta[m] for m in ms), 1), bacc=round(sc[0], 5), acc=round(sc[1], 5)))
    with open(HERE / "results_combo.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CFIELDS); w.writeheader(); w.writerows(rows)
    r58.log(f"COMBINE COMPLETE: {len(rows)} rows, {miss} episodes missing probabilities")


if __name__ == "__main__":
    cmd, args = sys.argv[1], list(map(int, sys.argv[2:]))
    {"prep": r58.prep, "finetune": finetune, "combine": combine, "plan": lambda: print(len(jobs()), "jobs")}[cmd](*args)
