"""Protocol constants/checks for the five-bank paired-control design audit.

This is a guardrail, not donor training code. The confirmatory runner must record
all derived seeds and generated-array hashes in its own immutable manifest.
"""
BANKS = 5
TRUTH_SEEDS = tuple(range(51001, 51006))
INPUT_SEEDS = tuple(range(61001, 61006))
INIT_SEEDS = tuple(range(71001, 71006))
BATCH_SEEDS = tuple(range(81001, 81006))
TASK_SEEDS = tuple(range(92001, 92006))
SUPPORT_SEEDS = tuple(range(93001, 93006))
QUERY_SEEDS = tuple(range(94001, 94006))
DIAGNOSTIC_SEED = 91001


def validate_seed_plan():
    namespaces = (
        TRUTH_SEEDS, INPUT_SEEDS, INIT_SEEDS, BATCH_SEEDS,
        TASK_SEEDS, SUPPORT_SEEDS, QUERY_SEEDS,
    )
    assert all(len(values) == BANKS for values in namespaces)
    flat = [seed for values in namespaces for seed in values]
    assert len(flat) == len(set(flat)), "RNG namespace collision"
    assert DIAGNOSTIC_SEED not in set(flat)
    # Each bank has a unique seed in every namespace; within-bank paired
    # relevant/unrelated controls intentionally share that bank's input and
    # minibatch streams, while truth seeds remain distinct.
    for i in range(BANKS):
        assert TRUTH_SEEDS[i] != INPUT_SEEDS[i]
        assert INPUT_SEEDS[i] != BATCH_SEEDS[i]
    return True


if __name__ == "__main__":
    validate_seed_plan()
    print("seed namespace checks passed; no training performed")
