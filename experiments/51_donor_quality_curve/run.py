"""Exp 51: donor quality curve. One seed per invocation: python run.py SEED"""

import os
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True  # never write __pycache__ into exp 09's folder
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "09_donor_compiler"))

import csv
import itertools
import json
import time

import numpy as np
import torch

torch.set_num_threads(1)

from source import DONORS, ParallelMLP, truths, uniform  # noqa: E402
from compiler import candidates, predict, responses, solve  # noqa: E402
from benchmark import kernel_fit, network_prediction, nmse, ordinary_models  # noqa: E402

BUDGETS = (0, 10, 20, 40, 80, 160, 320, 640)
SIGMAS = (0.3, 1.0, 3.0)
FAMILIES = (("pair", 2, 12), ("triple", 3, 12))
SUPPORTS = (32, 64)


def seeds(s):
    return dict(truth=51000 + s, inputs=51100 + s, init=51200 + s, batches=51300 + s,
                noise=51400 + s, split=51500 + s, tasks=(51600 + s, 51700 + s))


def train_bank(init_state, xt, yt, ids, steps):
    bank = ParallelMLP(DONORS)
    bank.load_state_dict(init_state)
    if steps:
        opt = torch.optim.AdamW(bank.parameters(), lr=0.002, weight_decay=0.0001)
        drops = {round(0.625 * steps), round(0.875 * steps)}
        for step in range(steps):
            if step in drops:
                opt.param_groups[0]["lr"] *= 0.4
            b = torch.from_numpy(ids[step])
            opt.zero_grad(set_to_none=True)
            (bank(xt[b].expand(DONORS, -1, -1)) - yt[:, b]).square().mean().backward()
            opt.step()
    return bank.eval()


def episodes(S, mean, std):
    triples = set()
    for fam_index, (family, arity, count) in enumerate(FAMILIES):
        groups = [g for g in itertools.combinations(range(DONORS), arity) if g not in triples]
        np.random.default_rng([S["split"], fam_index]).shuffle(groups)
        if family == "triple":
            triples.update(groups[:4 + count])
        for group in groups[4:4 + count]:
            for task_seed in S["tasks"]:
                rng = np.random.default_rng([task_seed, S["split"], fam_index, *group])
                x = np.concatenate((uniform(rng, 64), uniform(rng, 1_024)))
                z = (truths(x, S["truth"]) - mean) / std
                a = z[:, group]
                signed = lambda n, lo, hi: rng.uniform(lo, hi, n) * rng.choice([-1, 1], n)
                affine = a @ signed(arity, 0.30, 0.80)
                if family == "pair":
                    y = affine + signed(1, 0.70, 1.35)[0] * a.prod(1)
                else:
                    cross = np.stack([a[:, i] * a[:, j] for i, j in itertools.combinations(range(3), 2)], 1)
                    y = affine + cross @ signed(3, 0.20, 0.60) + signed(1, 0.50, 0.90)[0] * a.prod(1)
                yield {"family": family, "seed": task_seed, "group": group, "x": x,
                       "y": y + rng.uniform(-0.35, 0.35), "z": z}


def main(s):
    S = seeds(s)
    t0 = time.perf_counter()
    rng = np.random.default_rng(S["inputs"])
    x = uniform(rng, 24_576)
    y = truths(x, S["truth"])
    mean, std = y.mean(0), y.std(0)
    ys = ((y - mean) / std).T.copy()  # [12, N]
    xp = uniform(rng, 4_096)
    yp = (truths(xp, S["truth"]) - mean) / std
    noise = np.random.default_rng(S["noise"]).normal(size=ys.shape).astype(np.float32)
    ids = np.random.default_rng(S["batches"]).integers(len(x), size=(max(BUDGETS), 256))
    torch.manual_seed(S["init"])
    init_state = {k: v.clone() for k, v in ParallelMLP(DONORS).state_dict().items()}
    xt = torch.from_numpy(x)

    conditions = [(f"T{T}", T, 0.0) for T in BUDGETS] + [(f"T640_noise{sg}", 640, sg) for sg in SIGMAS]
    banks, probe = {}, {}
    for name, T, sg in conditions:
        b0 = time.perf_counter()
        yt = torch.from_numpy(ys + sg * noise) if sg else torch.from_numpy(ys)
        bank = train_bank(init_state, xt, yt, ids, T)
        pred = responses(bank, xp)
        per = (((pred - yp) ** 2).mean(0) / yp.var(0)).tolist()
        banks[name] = bank
        probe[name] = {"steps": T, "sigma": sg, "probe_nmse": per, "median": float(np.median(per)),
                       "train_s": time.perf_counter() - b0}
        print(f"seed {s} {name}: probe median {probe[name]['median']:.4g} ({probe[name]['train_s']:.0f}s)", flush=True)

    tasks = list(episodes(S, mean, std))
    ordinary_models(tasks, torch.device("cpu"))
    specs = candidates(DONORS)
    rows = []

    def add(cond, method, task, n, pred, sel=None):
        g = "-".join(map(str, task["group"]))
        rows.append({"seed": s, "condition": cond,
                     "probe_median": probe[cond]["median"] if cond in probe else "",
                     "family": task["family"], "task_seed": task["seed"], "group": g, "support": n,
                     "method": method, "nmse": nmse(task["y"][64:], pred),
                     "selected": "" if sel is None else "-".join(map(str, sel)),
                     "exact_group": "" if sel is None else int(tuple(sel) == task["group"])})

    for task in tasks:
        xq, yq, zq = task["x"][64:], task["y"][64:], task["z"][64:]
        resp = {name: responses(bank, task["x"]) for name, bank in banks.items()}
        for n in SUPPORTS:
            xs, ysup = task["x"][:n], task["y"][:n]
            model, ym, sy, _ = task["scratch"].pop(n)
            add("none", "support_mlp", task, n, ym + sy * network_prediction(model, xq))
            add("none", "raw_rbf", task, n, kernel_fit(xs.astype(np.float64), ysup, "rbf")(xq.astype(np.float64)))
            sol = solve(task["z"][:n], ysup, specs)
            add("none", "exact_compiler", task, n, predict(zq, sol), sol[0])
            for name in banks:
                zs_, zq_ = resp[name][:n], resp[name][64:]
                sol = solve(zs_, ysup, specs)
                add(name, "compiler", task, n, predict(zq_, sol), sol[0])
                add(name, "donor_rbf", task, n, kernel_fit(zs_, ysup, "rbf")(zq_))
    out = os.path.join(HERE, f"results_seed{s}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"seed": s, "seeds": S, "conditions": probe, "wall_s": time.perf_counter() - t0,
            "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads()}
    with open(os.path.join(HERE, f"probe_seed{s}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"seed {s}: {len(rows)} rows in {meta['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
