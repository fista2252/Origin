"""Active task identification: one CPU pilot; no optimizer for the compiled model."""
import itertools
import json
import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

D, BUDGETS = 8, (4, 8, 16)
TRIALS = 96
SEED = 390147
X = ((np.arange(2**D)[:, None] >> np.arange(D)) & 1).astype(np.int64)
TRIPLES = list(itertools.combinations(range(D), 3))
SELECTORS = np.zeros((len(TRIPLES), D), dtype=np.int64)
for i, triple in enumerate(TRIPLES):
    SELECTORS[i, list(triple)] = 1
# Compiled model: y = int(w @ x + b > 0). Doubled integer weights avoid ties.
W = np.vstack([2 * SELECTORS, -2 * SELECTORS])
BIAS = np.repeat([-3, 3], len(TRIPLES))
PREDS = ((W @ X.T + BIAS[:, None]) > 0).astype(np.float64)


def fixed_design(p):
    """Greedily distinguish the most unresolved pairs before seeing any label."""
    groups = np.zeros(len(p), dtype=np.int64)
    used = []
    for _ in range(max(BUDGETS)):
        scores = np.zeros(p.shape[1])
        for g in np.unique(groups):
            members = p[groups == g]
            ones = members.sum(axis=0)
            scores += ones * (len(members) - ones)
        scores[used] = -1
        j = int(scores.argmax())
        used.append(j)
        _, groups = np.unique(2 * groups + p[:, j].astype(int), return_inverse=True)
    return used


def fit(policy, p, labels, rng, flip, design, ridge_x, results, test, truth, target):
    mass = np.full(len(p), 1 / len(p))
    used = []
    expected_noise = max(0.02, flip)
    passive = rng.permutation(p.shape[1])
    start = time.perf_counter()
    for t in range(max(BUDGETS)):
        if policy == "adaptive":
            scores = 0.5 - np.abs(mass @ p - 0.5)
            scores[used] = -1
            j = int(scores.argmax())
        elif policy == "fixed":
            j = design[t]
        else:
            j = int(passive[t])
        used.append(j)
        y = labels[j]
        mass *= np.where(p[:, j] == y, 1 - expected_noise, expected_noise)
        mass /= mass.sum()
        if t + 1 not in BUDGETS:
            continue
        i = int(mass.argmax())
        acc = float((PREDS[i, test] == truth[test]).mean())
        results.append((policy, t+1, acc, int(i == target), float(mass[i]), time.perf_counter()-start))
        if policy == "passive":
            # Same input/label observations, but no hypothesis-library prior.
            # Fit a conventional ridge linear classifier with unregularized bias.
            z = ridge_x[used]
            pen = np.diag([0.5] * D + [0.0])
            base = np.linalg.solve(z.T @ z + pen, z.T @ (2 * labels[used] - 1))
            pred = (np.column_stack([X[test], np.ones(len(test))]) @ base) >= 0
            results.append(("passive_ridge", t+1, float((pred == truth[test]).mean()), None, None, None))
    assert len(set(used)) == max(BUDGETS)


def run():
    start = time.perf_counter()
    assert np.unique(PREDS, axis=0).shape[0] == 112
    data = []
    for trial in range(TRIALS):
        rng = np.random.default_rng(SEED + trial)
        order = rng.permutation(len(X))
        pool, test = order[:128], order[128:]
        assert not set(pool).intersection(test)
        p = np.ascontiguousarray(PREDS[:, pool])
        start_design = time.perf_counter()
        design = fixed_design(p)
        design_ms = 1000 * (time.perf_counter() - start_design)
        target = int(rng.integers(len(W)))
        i = int(rng.integers(len(TRIPLES)))
        j = int(rng.choice([k for k, tr in enumerate(TRIPLES) if not set(tr) & set(TRIPLES[i])]))
        xor = np.logical_xor(PREDS[i], PREDS[j])
        assert not np.any(np.all(PREDS == xor, axis=1))
        ridge_x = np.column_stack([X[pool], np.ones(len(pool))])
        for family, truth, rule_id in [("in_library", PREDS[target], target), ("out_of_library_xor", xor, -1)]:
            for noise in (0.0, 0.1):
                # All policies see the same preflipped label if they query the same input.
                labels = np.logical_xor(truth[pool], rng.random(len(pool)) < noise).astype(int)
                rows = []
                for policy in ("adaptive", "fixed", "passive"):
                    fit(policy, p, labels, rng, noise, design, ridge_x, rows, test, truth, rule_id)
                for policy, budget, accuracy, exact, posterior, elapsed in rows:
                    data.append(dict(trial=trial, family=family, noise=noise, policy=policy, budget=budget,
                                     accuracy=accuracy, exact=exact if rule_id >= 0 else None,
                                     posterior=posterior, elapsed_ms=1000*elapsed if elapsed is not None else None,
                                     fixed_design_ms=design_ms if policy == "fixed" else None))
    summary = []
    for key in sorted(set((r["family"],r["noise"],r["budget"],r["policy"]) for r in data)):
        fam, noise, budget, policy = key
        rows = [r for r in data if (r["family"],r["noise"],r["budget"],r["policy"]) == key]
        def mean(col):
            v = [r[col] for r in rows if r[col] is not None]
            return round(float(np.mean(v)), 6) if v else None
        summary.append(dict(family=fam, noise=noise, budget=budget, policy=policy, n=len(rows),
                            accuracy=mean("accuracy"), exact=mean("exact"), posterior=mean("posterior"),
                            elapsed_ms=mean("elapsed_ms"), fixed_design_ms=mean("fixed_design_ms")))
    assert len(data) == TRIALS * 2 * 2 * 3 * 4
    assert all(0 <= r["accuracy"] <= 1 for r in data)
    print(json.dumps(dict(seed=SEED, trials=TRIALS, seconds=round(time.perf_counter()-start,3),
                          summary=summary, rows=data), indent=2))


if __name__ == "__main__":
    run()
