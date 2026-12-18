"""Exp 50: exp 09 compiler with K distractor donors. Usage: python run.py [worlds...]"""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import csv, itertools, json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "09_donor_compiler"))
import source
from source import DONORS, ParallelMLP, truths, uniform
from compiler import candidates, solve, predict

torch.set_num_threads(1)
CPU = torch.device("cpu")
WORLDS = {
    0: dict(rel=1103, dis=(2203, 7103, 7203), inp=3907, init=8869, sched=3209, tasks=(40109, 40111)),
    1: dict(rel=5101, dis=(5102, 5103, 5104), inp=5907, init=5869, sched=5209, tasks=(41109, 41111)),
    2: dict(rel=6101, dis=(6102, 6103, 6104), inp=6907, init=6869, sched=6209, tasks=(42109, 42111)),
}
KS, SUPPORTS = (0, 12, 36), (32, 64)


def train_members(seeds, inp, init, sched):
    """exp 09 source.train recipe, generalised to 12*len(seeds) members."""
    m = DONORS * len(seeds)
    rng = np.random.default_rng(inp)
    x = uniform(rng, 24_576)
    y = np.concatenate([truths(x, s) for s in seeds], axis=1)
    mean, std = y.mean(0), y.std(0)
    xt, yt = torch.from_numpy(x), torch.from_numpy(((y - mean) / std).T.copy())
    torch.manual_seed(init)
    bank = ParallelMLP(m)
    opt = torch.optim.AdamW(bank.parameters(), lr=0.002, weight_decay=0.0001)
    gen = np.random.default_rng(sched)
    for step in range(640):
        if step in (400, 560):
            opt.param_groups[0]["lr"] *= 0.4
        ids = torch.from_numpy(gen.integers(len(x), size=256))
        opt.zero_grad(set_to_none=True)
        (bank(xt[ids].expand(m, -1, -1)) - yt[:, ids]).square().mean().backward()
        opt.step()
    xq = uniform(rng, 4_096)
    yq = (np.concatenate([truths(xq, s) for s in seeds], 1) - mean) / std
    with torch.inference_mode():
        yhat = torch.cat([bank(c.expand(m, -1, -1)).T for c in torch.from_numpy(xq).split(256)]).numpy()
    nmse = ((yhat - yq) ** 2).mean(0) / yq.var(0)
    return {k: v.clone() for k, v in bank.state_dict().items()}, mean, std, nmse


def build_world(w):
    """Return state dict of 48 members (12 relevant then 36 distractors), relevant mean/std, probe NMSE."""
    cfg, out = WORLDS[w], HERE / f"world{w}"
    out.mkdir(exist_ok=True)
    path = out / "bank48.pt"
    if path.is_file():
        d = torch.load(path, weights_only=True)
        return d["state"], d["mean"].numpy(), d["std"].numpy(), d["nmse"].numpy()
    t0 = time.perf_counter()
    if w == 0:  # exact exp 09 recipe for the first 24 donors, then 24 extra distractors
        source.train(out, CPU)
        saved = torch.load(out / "bank.pt", weights_only=True)
        nm0 = np.array(json.loads((out / "source_fit.json").read_text())["source_probe_nmse_relevant"]
                       + json.loads((out / "source_fit.json").read_text())["source_probe_nmse_unrelated"])
        extra, _, _, nm1 = train_members(cfg["dis"][1:], cfg["inp"], 9869, 9209)
        state = {k: torch.cat([saved["trained"][k], extra[k]]) for k in extra}
        mean, std, nmse = saved["mean"].numpy()[:DONORS], saved["std"].numpy()[:DONORS], np.concatenate([nm0, nm1])
        (out / "bank.pt").unlink()
    else:
        state, mean, std, nmse = train_members((cfg["rel"],) + cfg["dis"], cfg["inp"], cfg["init"], cfg["sched"])
        mean, std = mean[:DONORS], std[:DONORS]
    torch.save({"state": state, "mean": torch.from_numpy(mean), "std": torch.from_numpy(std),
                "nmse": torch.from_numpy(nmse)}, path)
    print(f"world {w} trained in {time.perf_counter() - t0:.0f}s; probe NMSE median "
          f"relevant {np.median(nmse[:12]):.4f} distractor {np.median(nmse[12:]):.4f}", flush=True)
    return state, mean, std, nmse


def episodes(cfg, mean, std):
    """exp 09 benchmark.episodes(), pair+triple only, truth/task seeds substituted."""
    triples = set()
    for family, split_seed, arity, count in (("pair", 1553, 2, 12), ("triple", 1559, 3, 12)):
        groups = [g for g in itertools.combinations(range(DONORS), arity) if g not in triples]
        np.random.default_rng(split_seed).shuffle(groups)
        if family == "triple":
            triples.update(groups[:4 + count])
        for group in groups[4:4 + count]:
            for seed in cfg["tasks"]:
                rng = np.random.default_rng([seed, split_seed, *group])
                x = np.concatenate((uniform(rng, 64), uniform(rng, 1_024)))
                z = (truths(x, cfg["rel"]) - mean) / std
                a = z[:, group]
                signed = lambda n, lo, hi: rng.uniform(lo, hi, n) * rng.choice([-1, 1], n)
                affine = a @ signed(arity, 0.30, 0.80)
                if family == "pair":
                    y = affine + signed(1, 0.70, 1.35)[0] * a.prod(1)
                else:
                    cross = np.stack([a[:, i] * a[:, j] for i, j in itertools.combinations(range(3), 2)], 1)
                    y = affine + cross @ signed(3, 0.20, 0.60) + signed(1, 0.50, 0.90)[0] * a.prod(1)
                yield family, seed, group, x, y + rng.uniform(-0.35, 0.35)


def responses(bank, m, x):
    with torch.inference_mode():
        return bank(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).expand(m, -1, -1)).T.numpy().astype(np.float64)


def main():
    worlds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    rows = []
    for w in worlds:
        state, mean, std, nmse = build_world(w)
        bank = ParallelMLP(48)
        bank.load_state_dict(state)
        bank.eval()
        eps = list(episodes(WORLDS[w], mean, std))
        specs = {k: candidates(DONORS + k) for k in KS}
        t0 = time.perf_counter()
        for i, (family, seed, group, x, y) in enumerate(eps):
            z = responses(bank, 48, x)
            for n in SUPPORTS:
                for k in KS:
                    m = DONORS + k
                    tic = time.perf_counter()
                    sol = solve(z[:n, :m], y[:n], specs[k])
                    fit_s = time.perf_counter() - tic
                    pred = predict(z[64:, :m], sol)
                    yq = y[64:]
                    rows.append({"world": w, "family": family, "seed": seed, "group": "-".join(map(str, group)),
                                 "support": n, "K": k, "selected": "-".join(map(str, sol[0])),
                                 "exact_group": int(tuple(sol[0]) == group),
                                 "distractor_selected": int(any(j >= DONORS for j in sol[0])),
                                 "nmse": float(np.mean((yq - pred) ** 2) / yq.var()), "fit_s": fit_s})
            if (i + 1) % 8 == 0:
                print(f"world {w}: scored {i + 1}/{len(eps)} ({time.perf_counter() - t0:.0f}s)", flush=True)
        (HERE / f"world{w}" / "probe_nmse.json").write_text(json.dumps(
            {"relevant": nmse[:12].tolist(), "distractor": nmse[12:].tolist()}, indent=1))
        with (HERE / f"results_world{w}.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows([r for r in rows if r["world"] == w])


if __name__ == "__main__":
    main()
