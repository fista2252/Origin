"""Five-bank replication of exp 09 (see PROTOCOL.md). Usage: python run.py [banks...]"""

import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments/09_donor_compiler"), str(ROOT / "audits/five_bank_hierarchical_rng")]

import numpy as np
import torch

import benchmark as bm
import seed_plan as sp
from compiler import load_banks
from source import DONORS, ParallelMLP, device_sync, truths, uniform

sp.validate()
FAMILIES = (("pair", 2, 12), ("triple", 3, 12), ("link", 3, 8))


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def train_bank(b, out, device):
    rng = np.random.default_rng(sp.SOURCE_INPUTS[b])
    x = uniform(rng, 24_576)
    y = np.concatenate([truths(x, sp.TRUTH_RELEVANT[b]), truths(x, sp.TRUTH_UNRELATED[b])], axis=1)
    mean, std = y.mean(0), y.std(0)
    xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(((y - mean) / std).T.copy()).to(device)
    torch.manual_seed(sp.INITIALIZATION[b])
    bank = ParallelMLP(DONORS * 2)
    with torch.no_grad():  # paired initialisation: unrelated arm starts from the relevant arm's weights
        for p in bank.parameters():
            p[DONORS:] = p[:DONORS]
    initial = {k: v[:DONORS].clone() for k, v in bank.state_dict().items()}
    bank.to(device)
    opt = torch.optim.AdamW(bank.parameters(), lr=0.002, weight_decay=0.0001)
    schedule = np.random.default_rng(sp.MINIBATCH_SCHEDULE[b]).integers(len(x), size=(640, 256))
    for step, ids in enumerate(schedule):
        if step in (400, 560):
            opt.param_groups[0]["lr"] *= 0.4
        ids = torch.from_numpy(ids).to(device)
        opt.zero_grad(set_to_none=True)
        (bank(xt[ids].expand(DONORS * 2, -1, -1)) - yt[:, ids]).square().mean().backward()
        opt.step()
    device_sync(device)
    xq = uniform(rng, 4_096)
    yq = (np.concatenate([truths(xq, sp.TRUTH_RELEVANT[b]), truths(xq, sp.TRUTH_UNRELATED[b])], 1) - mean) / std
    with torch.inference_mode():
        yhat = torch.cat([bank(c.expand(DONORS * 2, -1, -1)).T.cpu()
                          for c in torch.from_numpy(xq).to(device).split(256)]).numpy()
    nmse = ((yhat - yq) ** 2).mean(0) / yq.var(0)
    torch.save({"trained": {k: v.cpu() for k, v in bank.state_dict().items()}, "random": initial,
                "mean": torch.from_numpy(mean), "std": torch.from_numpy(std)}, out / "bank.pt")
    return {"source_inputs_sha256": sha(x), "truth_sha256": sha(y), "schedule_sha256": sha(schedule),
            "initial_sha256": sha(torch.cat([v.flatten() for v in initial.values()]).numpy()),
            "probe_nmse_relevant_median": float(np.median(nmse[:DONORS])),
            "probe_nmse_unrelated_median": float(np.median(nmse[DONORS:])),
            "source_fit_s": 0.0, "source_prepare_s": 0.0}


def episodes(b, mean, std):
    used_triples = set()
    for fi, (family, arity, count) in enumerate(FAMILIES):
        groups = [g for g in itertools.combinations(range(DONORS), arity) if g not in used_triples]
        np.random.default_rng([sp.TASK[b], fi]).shuffle(groups)
        if family == "triple":
            used_triples.update(groups[:4 + count])
        for gi, group in enumerate(groups[4:4 + count]):
            for t in range(2):
                key = [t, fi, *group]
                rng = np.random.default_rng([sp.TASK[b], *key])
                x = np.concatenate((uniform(np.random.default_rng([sp.SUPPORT[b], *key]), 64),
                                    uniform(np.random.default_rng([sp.QUERY[b], *key]), 1_024)))
                z = (truths(x, sp.TRUTH_RELEVANT[b]) - mean[:DONORS]) / std[:DONORS]
                a = z[:, group]
                signed = lambda n, lo, hi: rng.uniform(lo, hi, n) * rng.choice([-1, 1], n)
                affine = a @ signed(arity, 0.30, 0.80)
                if family == "pair":
                    y = affine + signed(1, 0.70, 1.35)[0] * a.prod(1)
                elif family == "triple":
                    cross = np.stack([a[:, i] * a[:, j] for i, j in itertools.combinations(range(3), 2)], 1)
                    y = affine + cross @ signed(3, 0.20, 0.60) + signed(1, 0.50, 0.90)[0] * a.prod(1)
                else:
                    y = np.tanh(rng.uniform(1.0, 2.5) * affine + rng.uniform(-0.5, 0.5)) + 0.15 * affine
                yield {"family": family, "seed": t, "group": group, "x": x, "y": y + rng.uniform(-0.35, 0.35),
                       "z": z, "export": gi == 0 and t == 0}


def run(b, device):
    out = HERE / f"bank{b}"
    out.mkdir(exist_ok=True)
    torch.manual_seed(8057)
    info = train_bank(b, out, device)
    banks, mean, std = load_banks(out / "bank.pt")
    tasks = list(episodes(b, mean, std))
    info["task_sha256"] = sha(np.concatenate([t["x"].ravel() for t in tasks] + [t["y"] for t in tasks]))
    bm.ordinary_models(tasks, device)
    rows, manifest = bm.evaluate(out, tasks, banks)
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(bm.summarize(rows, info), indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps({"bank": b, **info, "torch": torch.__version__,
                                                    "numpy": np.__version__, "device": str(device)}, indent=2) + "\n")
    print(f"bank {b} done: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for b in map(int, sys.argv[1:] or range(sp.BANKS)):
        run(b, device)
