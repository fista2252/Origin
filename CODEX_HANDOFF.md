# ORIGIN — canonical research handoff

Updated 16 December 2026. This is a research-only handoff, not merge approval. Main remains the authoritative project baseline. Treat branch reports as evidence to verify, not ground truth. Never merge, force-push, alter settings, spend money, use private samples/secrets, or run untrusted model code.

## Core decision

Original H1 remains unsupported: heterogeneous source weights have not yet shown improved strict zero-target-anchor, zero-target-data, zero-update synthesis at matched target-family exposure and compute. H1 is not disproven. H2 remains open. Keep strict weight-only synthesis separate from initialization, adaptation, pruning, distillation, donor composition, and fitted-head construction.

## Read first

1. `docs/ORIGINAL_HYPOTHESES.md`
2. `docs/JOURNEY.md`
3. `docs/V1_CHECKLIST.md`
4. `docs/HANDOFF.md` and `docs/PROGRESS.md`
5. Relevant frozen protocols and raw results linked below.

## Canonical evidence and correction ledger

- Main baseline: `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9` (previously verified main head; recheck before any future write).
- Experiment 09 donor compiler: 1,408 rows, 11 methods, 128 rows/method; pair/triple pass counts and saturation failure are documented in main's experiment record. This is few-shot donor composition/head fitting, not H1.
- Pair comparator audit: `research/donor-pair-clustered-audit`. Its original PROTOCOL.md contains two erroneous median values.
- Median correction: `research/pair-audit-median-correction`. Its README/results JSON are canonical for the corrected medians: 32-label median -0.00010363487821026971; 64-label median -0.00024553263340871406. Mean deltas and win counts remain +0.00011282315149736192 (7/12) and -0.00022431182971407838 (11/12), respectively.
- The prior bootstrap intervals were not re-certified by the median correction. Do not present them as independently rerun until the committed bootstrap script is executed against the exact CSV.
- Cross-branch audit: `audits/CANONICAL_PAIR_AUDIT_PROTOCOL.md` on this branch records the mismatch and canonical source-of-truth decision.

## Research branch map

The older `research/codex-handoff-45-46` snapshot lists the earlier solver, fast-solver, checkpoint transport/tomography, learned neuron span, trajectory, queue 19–42, and cross-architecture 43–44 work. Additional branches now include active-spec audits, CIFAR readiness, circuit 45–46 math audit, donor row audit, donor pair audit, H1 evidence/prior-art audits, handoff audits, lifecycle audit, and weight-covariance pilot. Search current branch heads before relying on any pinned SHA; branch names alone do not establish ancestry.

## Next discriminating work

1. Execute the pair median verifier and 50,000-resample group bootstrap in a bounded standard-library CPU environment against the exact CSV; preserve stdout, Python version, command, and file hash. This is a reproduction check, not new model evidence.
2. Then conduct a genuinely new empirical replication across at least three independently trained donor banks and fresh target groups. Freeze seeds, data splits, pair support, Bayesian comparator, exclusions, and hierarchical resampling before scoring.
3. Resume strict H1 only when a public, licensed, lineage-documented checkpoint collection is available. Split by task condition and source lineage; compare homogeneous vs heterogeneous generators, retrieval, aligned interpolation, PCA/ridge, and trained-target reference. No target anchors, target examples, or refinement in strict synthesis.
4. Keep pruning, data-free distillation, real-calibration distillation, few-shot adaptation, and weight-only generation as separate tracks.

## Standing constraints

Bound CPU work and retain memory headroom. No paid compute or external spending. Do not reconstruct private samples or access secrets. Preserve raw evidence and failed gates. If runtime/data access is blocked, perform a distinct reproducibility or literature audit and state the blocker. User retains all merge and scaling decisions.


## 17 December 2026 — independent pair-bootstrap rerun

A bounded reproducibility rerun was added on `research/pair-bootstrap-independent-rerun` under `audits/pair_bootstrap_independent_rerun/`.

- Source: main `experiments/09_donor_compiler/results.csv`, Git blob SHA `fe6b45bf3b56f819ba167a3fce6d0dc04f94157d`.
- Retrieved and parsed the full public CSV; verified 12 sorted target groups, both task seeds (40109, 40111), and both comparator methods for each support. Recomputed paired group deltas.
- Corrected medians reproduce exactly: 32 labels `-0.00010363487821026971`; 64 labels `-0.00024553263340871406`. Mean deltas and wins also reproduce.
- Independently ran the frozen 50,000-resample algorithm in Python on the extracted ordered group-delta vectors (seed 20261216, RNG reset per support). Obtained 32-label interval `[-0.000709508168889895, 0.0010690172083799626]` and 64-label interval `[-0.0003470143012193044, -0.00011786766220643503]`. These differ from the published intervals in both cases.
- Integrity limitation: no checked-out repository filesystem was available, so the committed full-CSV runner was not invoked locally against a saved CSV; the run used the complete CSV retrieved through GitHub and the extracted group deltas. Python version/stdout from the original prior run are unavailable. Do not assert why the intervals differ.
- Decision: bootstrap reproduction gate **FAILED / unresolved**. Do not use either interval as canonical until the committed runner is run against the exact CSV from a checkout and the original ordering/runtime behavior is explained. Corrected point estimates remain valid.
- Classification: Experiment 09 is few-shot donor composition/head fitting, not strict H1 weight-only synthesis, pruning, or distillation. The single donor bank still prevents independent-population inference.

Next discriminating action: run `python audits/pair_bootstrap_independent_rerun/bootstrap_audit.py experiments/09_donor_compiler/results.csv` from a clean checkout of this branch with Python version and stdout captured; then compare the resulting group order and intervals with both historical implementations. After resolving that, prioritize three independently trained donor banks with fresh target groups. Strict H1 remains blocked on a licensed, provenance-verified checkpoint corpus with accessible weights.
