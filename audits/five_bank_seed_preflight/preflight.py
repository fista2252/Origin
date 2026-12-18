"""CPU-only preflight for independent donor-bank RNG streams.

This copies the source truth function from experiments/09_donor_compiler/source.py.
It does not train donor networks or score target tasks.
"""
import hashlib
import json
import numpy as np

DIM, DONORS = 8, 12
TRUTH_SEEDS = [51001, 51002, 51003, 51004, 51005]
INPUT_SEEDS = [61001, 61002, 61003, 61004, 61005]
INIT_SEEDS = [71001, 71002, 71003, 71004, 71005]
BATCH_SEEDS = [81001, 81002, 81003, 81004, 81005]
EVAL_SEED = 91001


def truths(x, seed):
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(DIM, DONORS, 4))
    directions /= np.linalg.norm(directions, axis=0)
    p, q, r, s = np.einsum("nd,dkj->jnk", x, directions) * np.sqrt(3)
    a, b, c, d = rng.uniform(-0.6, 0.6, (4, DONORS))
    return (np.sin(1.30*p+a) + 0.72*np.tanh(1.2*q+0.3*p+b)
            + 0.46*np.sin(0.75*r*q+c) + 0.44*np.cos(1.05*s-0.45*p+d)).astype(np.float32)


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def run():
    x_eval = np.random.default_rng(EVAL_SEED).uniform(-1, 1, (10_000, DIM)).astype(np.float32)
    bank_arrays, input_arrays = [], []
    for truth_seed, input_seed in zip(TRUTH_SEEDS, INPUT_SEEDS):
        bank_arrays.append(truths(x_eval, truth_seed))
        input_arrays.append(np.random.default_rng(input_seed).uniform(-1, 1, (24_576, DIM)).astype(np.float32))
    corr = np.corrcoef(np.concatenate(bank_arrays, axis=1), rowvar=False)
    within, cross = [], []
    for i in range(60):
        for j in range(i + 1, 60):
            (within if i // DONORS == j // DONORS else cross).append(abs(float(corr[i, j])))
    truth_hashes = [sha(a) for a in bank_arrays]
    input_hashes = [sha(a) for a in input_arrays]
    row_sets = [set(map(tuple, a.tolist())) for a in input_arrays]
    row_overlaps = [len(row_sets[i] & row_sets[j]) for i in range(5) for j in range(i + 1, 5)]
    # Distinct seed namespaces are also checked, not just uniqueness within a namespace.
    reserved_seeds = TRUTH_SEEDS + INPUT_SEEDS + INIT_SEEDS + BATCH_SEEDS
    assert len(set(truth_hashes)) == 5
    assert len(set(input_hashes)) == 5
    assert row_overlaps == [0] * 10
    assert len(set(reserved_seeds)) == 20
    assert all(a.shape == (10_000, 12) and np.isfinite(a).all() for a in bank_arrays)
    assert all(a.shape == (24_576, 8) and np.isfinite(a).all() for a in input_arrays)
    return {
        "truth_seeds": TRUTH_SEEDS, "input_seeds": INPUT_SEEDS,
        "initialization_seeds_reserved_only": INIT_SEEDS,
        "minibatch_seeds_reserved_only": BATCH_SEEDS, "evaluation_seed": EVAL_SEED,
        "truth_sha256": truth_hashes, "input_sha256": input_hashes,
        "distinct_reserved_seed_count": len(set(reserved_seeds)),
        "pairwise_exact_source_input_row_overlaps": row_overlaps,
        "within_abs_pearson_pairs": len(within), "cross_abs_pearson_pairs": len(cross),
        "within_abs_pearson_median": float(np.median(within)),
        "within_abs_pearson_p95": float(np.quantile(within, .95)),
        "cross_abs_pearson_median": float(np.median(cross)),
        "cross_abs_pearson_p95": float(np.quantile(cross, .95)),
        "cross_abs_pearson_max": float(np.max(cross)),
        "donor_training_performed": False, "target_scoring_performed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
