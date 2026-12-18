# H1 pilot 27 — independent static reproducibility audit

Date: 2026-12-15. Audit only; no new model training or scored experiment was run in this session. Main remains unchanged.

## Scope and provenance

Inspected the pinned queue branch `research/queue-19-42` at `074e98dfc0dad5eabd8956322d122a112d109f88`, including:
- `experiments/19_42_queue_triage/PROTOCOL.md`
- `experiments/19_42_queue_triage/FREEZE.sha256`
- `experiments/19_42_queue_triage/generator.py`
- `experiments/19_42_queue_triage/generator.csv`
- `experiments/19_42_queue_triage/README.md`
- `tests.log` and `replay.log`

The freeze manifest lists SHA-256 digests for the protocol and source files; the checked-in test log reports 4/4 core tests passing and replay log reports exact replay on digits/cancer/diabetes. This audit did not independently recompute those hashes or rerun the full queue.

## Protocol reconstruction

The 27–30 protocol specifies synthetic nonlinear regression with 8→16→1 ReLU networks, three families (sine, softsign, local product), and a shared angle descriptor. Twelve source angles are evenly spaced; six interleaved angles are held out. Three seeds (6301, 6307, 6313) are used. Each source checkpoint is trained on 512 examples. Target evaluation uses a fresh 512 examples, and a separately trained target reference is reported.

For experiment 27, the generator sees descriptors and source checkpoints only: no target examples, target anchor checkpoint, or query feedback. The key matched comparison uses 12 source checkpoints in both conditions:
- homogeneous: 4 target-family anchor-family checkpoints plus 8 additional checkpoints from the same family;
- heterogeneous: the same 4 target-family checkpoints plus 8 checkpoints drawn from the other two families.

The canonical ridge baseline uses the same ridge penalty (0.01) and canonicalizes ReLU scale/permutation. A family-indicator condition is also reported. This is weight-only conditional synthesis within a deliberately shared synthetic grammar, not pruning, distillation, or target adaptation.

## Independent aggregate calculation from checked-in raw CSV

Parsed all 756 experiment-27 rows (54 target episodes × 14 reported methods; repeated method rows are not independent target tasks). For the 54 paired target episodes, mean NMSE:

| Method | Mean NMSE |
|---|---:|
| Homogeneous 12, canonical ridge | 0.651262 |
| Heterogeneous 12, canonical ridge | 0.732211 |
| Same-family 4, canonical ridge | 0.224903 |
| Full-12 nearest source | 0.153398 |
| Separately trained target reference | 0.045249 |

Lower is better. Heterogeneous minus homogeneous is +0.080950 absolute mean NMSE, about 12.4% worse relative to homogeneous. Per-family means:
- sine: homogeneous 0.581264; heterogeneous 0.695382;
- softsign: homogeneous 0.626417; heterogeneous 0.731729;
- product: homogeneous 0.746104; heterogeneous 0.769523.

Thus the frozen pilot-27 gate fails: heterogeneous canonical synthesis does not beat homogeneous on any of the three families, and is also far behind retrieval and same-family controls. This independently reproduces the README aggregate values to rounding.

## Audit findings and limits

1. The result is consistent with the frozen negative decision; no evidence supports H1 in this synthetic grammar.
2. The comparison is reasonably controlled for source-checkpoint count, four same-family anchors, target task descriptor, architecture, and ridge penalty. It is not a matched compute/lifecycle study: source models have training costs and the per-method timing in the CSV is only the final ridge fit, not source training or all preprocessing.
3. There are 54 target episodes, but only 18 per family and three source/target seeds; the 756 CSV rows must not be presented as 756 independent replications. Seeds share the same task grammar and source-angle design.
4. This does not falsify broad H1. All tasks share one hand-designed low-dimensional grammar and architecture. It does falsify the specific tested claim that mixing the two other synthetic families into this 12-checkpoint bank improves held-out-angle synthesis under this protocol.
5. The family-indicator model is a separate method; it should not be conflated with the primary canonical heterogeneous comparison.
6. Static source/result review is not an independent rerun. Full reproduction remains outstanding.

## Decision

Archive this negative result; do not repeat the same 27 synthetic family-mixture experiment with cosmetic changes. Keep H1 open. The next discriminating H1 experiment should use an independently sourced public model population with multiple genuinely different training lineages and a target-family-held-out split, while matching target-family exposure, architecture-compatible parameter count, optimizer/training compute, and source selection budget. Compare a separately trained homogeneous generator, heterogeneous generator, nearest checkpoint, aligned interpolation, PCA/ridge, and retrieval. Pre-register zero-update functional metrics and require a paired benefit on at least two real task families before scaling. If licensed pretrained checkpoints are unavailable, report the blocker rather than substituting synthetic proxy models.
