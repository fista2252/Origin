"""Run a frozen, matched comparison of the transfer solver and residual extension."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "2"
sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "transfer"))

# This file is launched as __main__. The imported evaluator is the original transfer harness.
import evaluate as transfer
import residual_solver

SEEDS = (49009, 49019, 49031)
GROUPS = {
    "pair": ((0, 5), (1, 7), (2, 6), (3, 7)),
    "triple": ((0, 2, 5), (1, 3, 7), (2, 4, 5), (3, 5, 6)),
}
FAMILIES = ("asymmetric", "linear_plus_tanh", "arctan")


def link(name, index):
    if name == "linear_plus_tanh":
        return index + 0.5 * np.tanh(index)
    return original_link(name, index)


original_link = transfer.link


def tasks():
    public, private = [], []
    for arity, groups in GROUPS.items():
        for seed in SEEDS:
            for group_index, group in enumerate(groups):
                sequence = [seed, len(group), group_index]
                rng = np.random.default_rng(np.random.SeedSequence(sequence))
                x = rng.uniform(-1, 1, (32, 4))
                query = rng.uniform(-1, 1, (1024, 4))
                coefficients = rng.uniform(0.75, 1.55, len(group)) * rng.choice((-1.0, 1.0), len(group))
                bias = rng.uniform(-0.35, 0.35)
                index = transfer.sources(x)[:, group] @ coefficients + bias
                for family in FAMILIES:
                    y = link(family, index)[:, None]
                    for array in (x, y, query):
                        array.setflags(write=False)
                    public.append((len(public), x, y, query))
                    private.append((f"{arity}_{family}", seed, group, family, coefficients, bias))
    return public, private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    frozen_path = HERE / "frozen.json"
    hashes = transfer.source_hashes()
    for path in (HERE / "evaluate.py", HERE / "residual_solver.py"):
        hashes[path.relative_to(HERE.parent).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.freeze:
        with frozen_path.open("x", encoding="utf-8") as stream:
            json.dump(hashes, stream, indent=2)
            stream.write("\n")
        return
    assert json.loads(frozen_path.read_text(encoding="utf-8")) == hashes
    assert not set(SEEDS).intersection(transfer.PILOT_SEEDS + transfer.TEST_SEEDS)
    assert not set(GROUPS["pair"]).intersection(transfer.PILOT_PAIRS + transfer.TEST_PAIRS)
    assert not set(GROUPS["triple"]).intersection(transfer.PILOT_TRIPLES + transfer.TEST_TRIPLES)
    transfer.METHODS = {
        "original": (transfer.transfer_solver.compile_task, transfer.transfer_model.predict),
        "residual": (residual_solver.compile_task, residual_solver.predict),
    }
    transfer.link = link
    bank = transfer.compiler.fit_donors(transfer.sources, degree=12, threshold=0.00015)
    public, private = tasks()
    predictions, digest = transfer.inference(public, bank)
    print(f"Sealed predictions with SHA-256 {digest}", flush=True)
    rows, _ = transfer.score(predictions, public, private)
    results = {
        condition: {
            method: transfer.statistics([row for row in rows if row["condition"] == condition
                                         and row["method"] == method])
            for method in transfer.METHODS
        }
        for condition in dict.fromkeys(row["condition"] for row in rows)
    }
    with (HERE / "rows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = dict(seeds=SEEDS, threshold=transfer.LIMIT, cases=len(public), threads=2,
                  numpy=np.__version__, source_hashes=hashes, prediction_sha256=digest, results=results)
    (HERE / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for condition, methods in results.items():
        for method, stats in methods.items():
            print(f"{condition:22} {method:8} {stats['passed']:2}/{stats['n']:2} "
                  f"median {stats['median_nmse']:.7f} exact {stats['exact_groups']:2} "
                  f"build {stats['median_fit_ms']:.2f} ms")


if __name__ == "__main__":
    main()
