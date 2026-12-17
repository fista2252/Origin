# Pair bootstrap independent rerun

The corrected medians reproduce exactly from the ordered group deltas. The 50,000-resample intervals do **not** match the previously published intervals under the committed reference algorithm and seed.

See:
- `PROTOCOL.md` for the frozen rerun method and limitations.
- `bootstrap_audit.py` for a full-CSV reproducibility runner.
- `results.json` for exact outputs and the failed reproduction decision.

This does not change Experiment 09 or establish H1. The bootstrap discrepancy is unresolved. The next action is to execute the committed runner from a checked-out repository using the exact CSV blob and capture Python version/stdout; do not infer a cause from the interval discrepancy alone.
