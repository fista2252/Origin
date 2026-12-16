

## 16 December 2026 — pair-bootstrap reproduction audit

- New research-only branch: `research/pair-bootstrap-reproduction-audit`. Audit files: `audits/pair_bootstrap_reproduction_audit/README.md`, `recompute.py`, and `test_medians.py`.
- The 1,408-row Experiment 09 CSV on main (blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`) was fetched and filtered through the GitHub file API. The corrected 12 paired group deltas per support condition agree with the median-correction audit.
- Executed the published bootstrap loop in Python against those exact group deltas (50,000 percentile replicates; `random.Random(20261216)`; lexical group order). Recomputed intervals: pair/32 [-0.000709508168889895, 0.0012771494721614024]; pair/64 [-0.0003470143012193044, -0.00009705739814463886]. These differ slightly from the earlier published intervals [-0.0007140808, 0.0012848751] and [-0.0003474359, -0.0000963031]. Means, corrected medians and win counts remain unchanged. The exact raw-CSV Python script is committed for full local reproduction; the run executed the same bootstrap loop on the 24 extracted group deltas, not the committed end-to-end CSV script.
- Decision: the interval discrepancy is a reproducibility issue, not new model-performance evidence. The 32-label interval crosses zero; the 64-label interval remains below zero, so qualitative interpretation is unchanged. The result remains conditional on one donor bank and is few-shot donor composition/head fitting, not strict H1.
- Next: resolve why the original published interval values differ (including checking historical execution environment and group ordering) before citing either interval as canonical. Then prioritize independent donor-bank replication and the separate lineage-disjoint strict H1 checkpoint study.
