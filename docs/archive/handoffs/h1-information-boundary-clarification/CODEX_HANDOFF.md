# ORIGIN — current research handoff

Updated 2026-12-16. This is a research-only branch based directly on main `6a5cb7d60c7142c099a1cedc4b66fbe724558ca9`. Main must remain immutable. Do not merge, force-push, change settings, or approve a merge. Branch evidence is not authoritative until independently reproduced.

## Immediate decision

H1 remains unsupported, not disproven. The canonical H1 question is population-level: does adding heterogeneous auxiliary checkpoint populations improve complete zero-update synthesis when target-family training-population exposure is held identical? This does **not** mean the generator must never have seen any checkpoint from the target family. It means no information specific to the held-out target instance may enter synthesis.

Read:
1. `audits/H1_INFORMATION_BOUNDARY_AUDIT.md`
2. `audits/H1_INFORMATION_BOUNDARY_PROTOCOL.md`
3. `docs/ORIGINAL_HYPOTHESES.md`, `docs/V1_CHECKLIST.md`, `docs/JOURNEY.md`
4. Historical `research/codex-handoff-45-46/CODEX_HANDOFF.md`
5. `experiments/09_donor_compiler/PROTOCOL.md` only as a few-shot/adaptation comparator, not H1 evidence.

## Evidence / decision ledger

- Original H1 Stage 2 permits the same target-family source lineages in A/B/C, with B adding heterogeneous auxiliary weights. It separately forbids target-specific checkpoint, target examples, target evaluation feedback or refinement at generation.
- The original protocol explicitly distinguishes A1 (fixed target exposure, auxiliary slots masked) from A2 (fixed update budget, auxiliary slots replay target weights). Preserve both; do not claim either alone fully matches all quantities.
- Historical pilot-27 paired audit: heterogeneous canonical mean NMSE 0.7322113960 vs homogeneous 0.6512617932; heterogeneous worse on 37/54 episodes. Existing synthetic-protocol negative; not broad falsification.
- Experiment 09: positive narrow donor composition with 32/64 target labels, donor selection and fitted interaction head. This is few-shot adaptation, not strict H1.
- Experiments 45–46: exact shallow ReLU function extraction/approximation and compression; not weight-only H1.
- Covariance pilot: preregistered gate failed; do not continue tuning that implementation.
- CIFAR-10 CNN-s sample: not H1-eligible. Archive bytes/checksum, exact license, architecture schema and independent lineage mapping are not verified. Epoch 21–25 snapshots cannot be counted as five lineages without provenance.
- No model training or scoring in this branch. This run performed a source-level protocol consistency audit and froze a clearer contract.

## Taxonomy
- Weight-only synthesis: complete target tensors emitted from the frozen generator using only allowed architecture/task descriptor; no target-instance information or updates.
- Adaptation: target examples/labels, anchors, probes, recalibration, fitted heads, search or updates.
- Pruning: remove/zero weights or structures from an existing target/source model.
- Distillation: train a student using teacher logits/features/outputs.
- Retrieval/model soup/PCA-ridge are mandatory baselines, not evidence of a new generator.

## Next discriminating experiment

Do not train until a public corpus passes license, checksum, schema and lineage verification. Then use at least five source training lineages and three disjoint held-out target lineages; hold out task conditions too. Run A/B/C with exact shared target lineages and matched capacity, steps, data exposure and compute. Include A1/A2 accounting, nearest checkpoint, valid aligned interpolation/model soup, PCA/ridge and target-trained reference. At least five independent generator seeds. Freeze all outputs before held-out scoring. H1 gate: B improves NMSE by at least 10% over both A and C with paired uncertainty supporting the gain; H2 additionally beats the strongest simple baseline and passes functional novelty checks. Report every draw and failure.

If no corpus passes, do a literature/provenance review only. Do not replace missing real checkpoints with another synthetic grammar and claim cross-domain evidence.

## Resource and integrity rules

Public data only; verify licenses. Never execute untrusted model code. Use safe tensor loading. CPU jobs bounded to leave memory headroom. No paid jobs, external spending, secrets, private sample reconstruction, main writes, force-pushes or automatic merges. Preserve negative results and raw evidence.
