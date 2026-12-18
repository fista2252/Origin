# H1 evidence taxonomy and protocol-boundary audit

Date: 2026-12-16
Branch: research/h1-evidence-taxonomy-audit
Scope: independent documentary cross-check of the original hypothesis, research journey, V1 gates, and the frozen 45–46 handoff. No model was trained and no benchmark score was generated.

## Question

Which published ORIGIN results actually provide evidence for the original strict H1/H2 claim, and which are evidence for other tasks?

## Source documents inspected

- `docs/ORIGINAL_HYPOTHESES.md` on main (original proposal dated 10 December 2026).
- `docs/JOURNEY.md` on main.
- `docs/V1_CHECKLIST.md` on main.
- `CODEX_HANDOFF.md` on `research/codex-handoff-45-46`.
- `audits/CIFAR10_SAMPLE_LINEAGE_READINESS.md` on `research/cifar10-sample-readiness-audit`.
- `README.md` on `research/weight-covariance-pilot`.
- `audits/CIRCUIT45_46_MATH_SPOT_AUDIT.md` on `research/circuit45-46-math-audit`.

## Frozen classification

| Evidence | Correct category | Strict H1 evidence? | Boundary |
|---|---|---:|---|
| Original flat flow / graph flow / diffusion and retrieval comparisons | Weight-only generation pilots | Yes, but negative / weak | Small synthetic populations; retrieval dominates or generator copies; not real cross-lineage generalization |
| H1 pilot 27 homogeneous vs heterogeneous | Controlled synthetic weight-population comparison | Yes, directly relevant | Heterogeneous arm loses on the tested synthetic grammar; this rejects that implementation/protocol, not all H1 |
| Checkpoint transport and tomography | Target-anchored transport / restricted reconstruction | No | Target anchors or deliberately informative checkpoints make these different information regimes |
| Trajectory forecasting | Checkpoint-trajectory prediction | No | Forecasting later weights from a target trajectory is not zero-anchor construction |
| Experiments 43–44 stitching | Adapter fitting / output-space alignment | No | Fitted bridge/adapters and calibration probes are adaptation; affine ridge stitching is functionally ridge-logit distillation |
| Experiments 45–46 | Analytic function approximation / pruning | No | Exact Gaussian ReLU kernel identities and greedy neuron selection approximate an existing function; no heterogeneous weight generator or new task is constructed |
| Weight-covariance pilot | Functional metric / compression pilot | No | Failed cross-configuration generalization gate; must remain archived as a negative result for that method |
| Active task specification | Target-feedback identification | No | Queries/feedback from the target are information unavailable in strict H1 |
| Solver/compiler/donor bank studies | Few-shot component reuse and adaptation | No | The target support labels are used to select donors and fit a readout/head; positive results do not establish zero-update synthesis |
| CSV generator | Supervised task-specific model fitting | No | It is a useful product prototype, not evidence of weight-only transfer |
| Public Model Zoo / CIFAR sample audits | Dataset and prior-art readiness | No | No archive manifest or independent lineage count has yet been verified; no H1 score exists |

## Cross-check findings

1. The original proposal defines strict inference as producing a complete target state from source weights and allowed descriptors, without target checkpoints, target examples, target search, optimizer steps, distillation, or recalibration. The H1 comparison additionally requires matched target exposure and compute.
2. The research journey documents several genuinely relevant weight-only pilots, but also documents a large shift toward composition, stitching, function compilation, and support-conditioned donor reuse. Those later results may be valuable, but cannot be pooled into H1.
3. The V1 checklist's current positive donor-compiler evidence explicitly uses 32 or 64 target labels. It therefore belongs to few-shot adaptation/component reuse. Its partial model-scale and reload successes do not satisfy breadth, matched-quality, or lifecycle gates.
4. The 45–46 result is not a universal weight compression result. The independent audit reports missing companion raw rows/weights and no fresh teacher replay; the reported CNN quality gap remains a failed gate.
5. The CIFAR-10 sample's epoch-21–25 naming is not proof of five independent lineages. If these are snapshots from one training run, splitting them across train/test would leak the same lineage. The archive checksum and internal manifest have not yet been verified.
6. H1 remains open and unsupported. The synthetic H1 negative is evidence against the tested mixture method; the inaccessible archive is a blocker, not a negative result.

## Decision

Do not describe the current ORIGIN prototype as a demonstrated universal weight-space foundation model. Describe it as a research prototype spanning several distinct model-construction regimes, with the strict heterogeneous weight-only synthesis hypothesis still unproven.

Keep all reported results in their original categories. In particular, never count few-shot donor selection, adapter fitting, pruning, or distillation as strict H1 success.

## Next discriminating action (frozen, not run)

Resolve the public CIFAR sample archive before any scoring:

1. Retrieve only the public 44.8 MB archive identified in the existing readiness audit.
2. Verify MD5 `7d210344db91280ee0943dae089188b0` before extraction.
3. Inventory archive members without executing repository code or untrusted pickle payloads.
4. Determine model ID, architecture/config hash, training-run/seed identity, epoch, parent checkpoint, and license for every member.
5. Group all epoch snapshots from one training run into a single lineage.
6. Proceed to a pilot only if at least five independent source lineages and three held-out target lineages are evidenced. If metadata cannot establish this, stop confirmatory scoring and use the sample only for safe loader/serialization tests.

If the lineage gate passes, freeze the target/source split and seeds before scoring. Compare nearest-checkpoint retrieval, valid aligned mean/interpolation, PCA/ridge, homogeneous weight-space baseline, and heterogeneous variant. Match target-family checkpoint exposure and generator compute. Strict synthesis must use no target examples, target checkpoints, target gradients, or post-generation fitting. Report task- and lineage-paired results, not epoch files as independent samples.

## Limitations

This is a documentary audit of the cited repository records, not an independent reproduction of their experiments. No dataset archive was downloaded, no file checksum was verified, and no CPU training or accuracy test was run in this cycle. No new empirical result is claimed.
