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


## 17 December 2026 — strict H1 prior-art and pilot review

New review branch: research/strict-h1-prior-art-discriminating-review. See research_reviews/STRICT_H1_PRIOR_ART_AND_DECISIVE_PILOT_2026-12-17.md.

### Evidence / decision ledger
- Reviewed the original hypotheses, journey, V1 checklist, historical handoff 45–46, canonical pair handoff, covariance gate audit, covariance per-seed aggregation audit, five-bank seed preflight, and covariance pilot protocol/source/results.
- Covariance-prior gate is already failed across configurations; do not tune the same heuristic again. It is teacher-dependent functional approximation/unit selection, not H1.
- Five-bank preflight passed distinct truth/input hash and no exact source-input overlap checks, but did not initialize/train donors or score targets. It is not an empirical replication.
- Prior art reviewed: SANE (ICML 2024), D2NWG (ICLR 2025), Falk et al. public model-hub representations (2025), and Zeng et al. weight memorization analysis (CVPR 2026). Weight-space representations, conditional diffusion, and heterogeneous public-hub transfer are already prior art. The decisive ORIGIN gap is matched, lineage-disjoint, strict zero-update functional synthesis.
- No training, dataset download, or new score was performed because this run lacked a local checkout/runtime and verified archive bytes. Do not report this literature review as an experiment.

### Next discriminating action
1. Acquire or identify a public licensed raw-checkpoint archive with immutable version/checksum and run-level lineage metadata.
2. Apply the eligibility gate in the new review: >=5 source lineages per condition, >=3 held-out target lineages per condition, architecture/tensor compatibility, no shared initialization/duplicate/resumed lineage across partitions.
3. Freeze homogeneous vs heterogeneous generators and retrieval, alignment/interpolation, PCA/ridge, noise/Gaussian controls at matched source count and compute before scoring.
4. Score complete generated states immediately with zero target examples/anchors/updates. Keep target-trained reference privileged and separate.
5. If corpus eligibility fails, reject it and move to a different corpus; do not substitute synthetic adaptation or teacher pruning and call it H1.

H1 remains unsupported, not disproven. H2 remains open. No main changes, merge, force-push, paid compute, external spending, private data, or secrets.
