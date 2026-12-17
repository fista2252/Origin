"""Frozen hierarchical RNG namespaces for the five-bank confirmatory run.

Seeds specify streams only. The runner must implement the documented paired
operations (clone initial state; reuse input rows and minibatch schedule) and
hash every generated artifact before scoring.
"""
BANKS = 5
TRUTH_RELEVANT = tuple(range(51101, 51106))
TRUTH_UNRELATED = tuple(range(51201, 51206))
SOURCE_INPUTS = tuple(range(61001, 61006))
INITIALIZATION = tuple(range(71001, 71006))
MINIBATCH_SCHEDULE = tuple(range(81001, 81006))
TASK = tuple(range(92001, 92006))
SUPPORT = tuple(range(93001, 93006))
QUERY = tuple(range(94001, 94006))
DIAGNOSTIC = 91001

NAMESPACES = (
    TRUTH_RELEVANT, TRUTH_UNRELATED, SOURCE_INPUTS, INITIALIZATION,
    MINIBATCH_SCHEDULE, TASK, SUPPORT, QUERY,
)

def validate():
    assert all(len(ns) == BANKS for ns in NAMESPACES)
    flat = [seed for ns in NAMESPACES for seed in ns]
    assert len(flat) == 40 and len(set(flat)) == 40
    assert DIAGNOSTIC not in set(flat)
    for b in range(BANKS):
        assert TRUTH_RELEVANT[b] != TRUTH_UNRELATED[b]
        # One stream per bank intentionally drives paired inputs/init/order.
        assert SOURCE_INPUTS[b] != INITIALIZATION[b]
        assert INITIALIZATION[b] != MINIBATCH_SCHEDULE[b]
    return True

if __name__ == "__main__":
    validate()
    print("PASS: hierarchical seed namespaces; no training performed")
