# Model Zoo initialization-lineage claim: proof audit

Date: 2026-12-17
Branch: `research/modelzoo-init-lineage-proof-audit`

## Decision

**Downgrade the previous numerical claim; retain a narrower source-code inference.**

The prior report described six same-seed MNIST/Fashion-MNIST hash pairs. Inspection of its implementation shows that each pair was produced by calling the same `initialized_state_hash(seed)` function twice. The function accepts only a seed and constructs one hard-coded CNN; it receives no dataset identity or dataset-specific generator configuration. Thus the 6/6 equality is a deterministic self-repeat, not a separately instantiated MNIST-vs-Fashion-MNIST experiment. The six distinct-seed check is still a valid check that the reconstructed initializer changes across those seeds.

The upstream source does support a conditional conclusion: the inspected MNIST and Fashion-MNIST scripts use the same visible CNN settings, the same seed grid, and the same dataset split seed; the shared `NNmodule` resets Torch and NumPy seeds immediately before constructing the CNN; the CNN constructor consumes the same visible model parameters and uniform initializer. Under the same source revision, runtime, device behavior and deterministic operations, same numeric model seeds should therefore produce the same initial state.

This is a source-derived deterministic dependency, not an archive observation. No actual initial checkpoints, trained checkpoints, trial directories or archive checksums have been inspected. The exact 6/6 cross-dataset fingerprint claim must not be presented as an independently instantiated cross-dataset measurement.

## Evidence inspected

Upstream:
- `code/zoo_generators/train_zoo_mnist_uniform.py`
- `code/zoo_generators/train_zoo_f_mnist_uniform.py`
- `code/model_definitions/def_net.py`

ORIGIN parent:
- `audits/modelzoo_init_lineage/audit.py`
- `audits/modelzoo_init_lineage/PROTOCOL.md`
- `audits/modelzoo_init_lineage/REPORT.md`

The upstream `NNmodule` calls `torch.manual_seed(seed)` and `np.random.seed(seed)` immediately before selecting and constructing `CNN`. The inspected CNN initializer applies the configured initialization to each Conv2d/Linear weight and fills each bias with 0.01. Both dataset generator scripts visibly set the same CNN type, input channels, nonlinearity, dropout, initialization, batch size, epoch count, learning rate, weight decay and seed grid. Their dataset paths and dataset contents differ, but those values are not inputs to the CNN constructor.

The CNN has 2,464 parameters under the inspected architecture.

## Corrected interpretation

1. **Valid source-level inference:** same-seed initial states are expected to match when both dataset scripts use the same model construction path and reset the RNG identically.
2. **Not demonstrated:** separate dataset-specific execution traces or independently emitted initial-state files produce matching hashes.
3. **Not demonstrated:** trained checkpoints are identical. They should diverge under different training data/updates.
4. **Not demonstrated:** independent source lineages across the two dataset zoos. The same-seed pairing is a dependency that a lineage manifest should record.
5. **Not an H1/H2 result:** no generator, target task, zero-update synthesis, functional evaluation, adaptation, pruning or distillation was tested.

## Corrective protocol for the archive stage

Before using these zoos in any confirmatory split:
1. Obtain the licensed raw archives and verify their published checksums.
2. Inventory trial IDs, model seeds, dataset seeds, config hashes, parent/resume metadata and checkpoint paths without deserializing checkpoint payloads.
3. Treat equal model-seed IDs across MNIST and Fashion-MNIST as paired lineage candidates, not independent lineages.
4. If the archive contains saved pre-training states, compare their tensor names, shapes, dtypes and hashes using a safe weights-only reader in an isolated offline process.
5. Compare trained checkpoint hashes separately; do not infer equality from initialization.
6. Freeze the lineage grouping and split manifest before H1 scoring.

## Resource and execution statement

This was a source-level reproducibility review using public source text. No archive was downloaded, no checkpoint was loaded, no training or benchmark scoring occurred, and no paid compute or external spending was used. The previously committed 6/6 result is preserved in history; this report corrects its evidentiary interpretation rather than deleting it.

## Decision ledger

- Keep the deterministic source-level same-seed dependency as a design constraint.
- Downgrade the 6/6 figure from cross-dataset empirical confirmation to duplicate reconstruction self-consistency.
- Block any claim of archive-level lineage confirmation until raw archive metadata and checkpoint hashes are available.
- Keep strict H1 unsupported and H2 open.
- Do not substitute adaptation, pruning or distillation for zero-update weight synthesis.

## Next discriminating action

The next high-information action is archive provenance and metadata inspection, not another initializer replay. If a licensed archive cannot be obtained and verified with free resources, stop this corpus route and document the blocker. Once the corpus gate passes, use lineage-held-out target families and compare homogeneous/heterogeneous generators against nearest-checkpoint retrieval, aligned interpolation, PCA/ridge and a privileged trained-target reference under matched exposure and compute.
