# Cross-dataset Model Zoo initialization-lineage audit

Date: 2026-12-17

## Decision

**PASS for the reconstructed initializer; archive-level validation remains blocked.** The inspected MNIST and Fashion-MNIST generator definitions use the same CNN constructor/configuration and the same numeric seed grid. Reconstructing the published initialization on CPU yielded identical complete initial state hashes for all six tested same-seed pairs. All six different seeds yielded distinct hashes.

This is a lineage dependency at initialization, not evidence that the trained checkpoints remain identical. The datasets differ and subsequent optimization can make final weights diverge.

## Exact results

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, CPU, one Torch thread.

- Same-seed cross-dataset reconstructed state matches: **6/6**.
- Distinct tested seeds produce distinct state hashes: **6/6**.
- Parameters per reconstructed CNN: **2,464**.
- Unit assertions executed in the analysis runtime: **3 passed, 0 failed**.
- Full seed fingerprints: see `results.json`.

| Seed | SHA-256 of reconstructed initial state | Paired match |
|---:|---|---|
| 1 | `84b2e059f0de8e1203f2445dc9a498dcfbdf16060023c62ad23b8c776b0a974b` | Yes |
| 2 | `b9890db004b9d3984b61b367da8e57e0f42f0e4f88c0b2025c18a4ca967292be` | Yes |
| 3 | `6b22bfdf234d3938046edf20f24670ba211a9831c3fa8bd7337659e18beec06d` | Yes |
| 42 | `bba3522a65454ccba120cfb92745b2a9f49583b2ce1f606c8f717b5e365c16a3` | Yes |
| 999 | `c3237a77b758a347dc93461217d15cee8347c70b2077614af2da73939236d0c8` | Yes |
| 1000 | `495a52d6b26d932c7b8ed604fd6cf18bc2a01df0f1d79771b7f4d0ab44798e9d` | Yes |

## Why this matters

A dataset-level split alone is not enough to claim independent initialization lineages for these two zoos. If seed 42 from MNIST is placed in training and seed 42 from Fashion-MNIST is placed in held-out evaluation, the pair shares its reconstructed initial parameter state exactly. For any cross-dataset generalization analysis, group paired seed IDs across zoos or explicitly predeclare a paired-seed design and account for that dependency.

This finding strengthens the parent audit's recommendation to split at the underlying training-lineage level, not merely by dataset directory or checkpoint file.

## Frozen scope and limitations

- The protocol was committed before recording the results.
- The CPU replay uses a faithful transcription of the inspected upstream CNN constructor and initialization routine. It does not import upstream training code.
- No Model Zoo archive was downloaded; no archive SHA or checkpoint payload was inspected.
- No actual saved initial checkpoints were available to compare.
- No trained model checkpoints were loaded or compared.
- No dataset examples, labels, private data, or target-task observations were used.
- This is not a model-performance experiment and not evidence for H1 or H2.
- The committed test module still needs to be run from a clean checkout. Three equivalent assertions were executed in the analysis runtime; do not describe the GitHub test file as CI-passing.

## Next discriminating action

Before any MNIST/Fashion-MNIST H1 corpus is scored:
1. Obtain the exact licensed raw archives and verify archive checksums.
2. Inventory run configs, trial IDs, model seeds, dataset seeds, parent/resume metadata and checkpoint paths without deserializing weights.
3. Group equal seed IDs across both zoos as paired initialization lineages.
4. Safely inspect actual initial/early/final checkpoint hashes and tensor shapes using a weights-only isolated reader; do not execute untrusted pickle payloads.
5. If archive artifacts do not expose initial states, report that limitation and keep seed pairing as a source-code-derived dependency, not an observed archive fact.

Only after this lineage gate should a strict H1 pilot compare homogeneous and heterogeneous generators with retrieval, aligned interpolation, PCA/ridge, and trained-target upper-bound controls. Keep zero-update weight synthesis separate from adaptation, pruning and distillation.

## Files

- Frozen protocol: `audits/modelzoo_init_lineage/PROTOCOL.md`
- Reproduction script: `audits/modelzoo_init_lineage/audit.py`
- Tests: `audits/modelzoo_init_lineage/test_audit.py`
- Results: `audits/modelzoo_init_lineage/results.json`
- Parent source audit: `audits/MODELZOO_LINEAGE_LOADER_AUDIT_2026-12-17.md`

