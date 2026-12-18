# Model Zoo cross-dataset initialization-lineage audit

Date: 2026-12-17
Parent: `research/modelzoo-lineage-loader-audit`
Status: frozen before the committed deterministic replay.

## Question
Do the public ModelZoos/ModelZooDataset MNIST and Fashion-MNIST uniform CNN-s generator definitions create identical *initial* parameter states for the same numeric model seed? If yes, trial directories from the two dataset zoos are not fully independent at initialization, even though their subsequent training data differ.

## Scope and information boundary
This is a deterministic source-reconstruction audit, not a training benchmark, checkpoint-archive inspection, or H1 result. It uses no target examples, labels, private data, downloaded checkpoints, or paid compute. It does not claim the final trained checkpoints are identical.

## Frozen source conditions
Inspect the upstream `train_zoo_mnist_uniform.py`, `train_zoo_f_mnist_uniform.py`, and `def_net.py` at the public ModelZooDataset main source revision available on 2026-12-17.
Both generator scripts specify CNN, one input channel, tanh, dropout 0, uniform weight initialization, batch size 10, 50 epochs, learning rate 3e-4, weight decay 0, model seeds 1..1000, and dataset split seed 42. The CNN constructor is the same fixed 28x28 CNN with Conv2d(1,8,5), Conv2d(8,6,5), Conv2d(6,4,2), Linear(36,20), Linear(20,10); its `model::o_dim` setting is not passed to this CNN constructor.
The NN wrapper calls `torch.manual_seed(seed)` and `np.random.seed(seed)` immediately before constructing the model.

## Frozen procedure
1. Faithfully transcribe the inspected CNN module construction and initialization routine into a standalone CPU script; do not import or execute upstream training code.
2. For seeds [1, 2, 3, 42, 999, 1000], reset Torch and NumPy seeds and instantiate the model twice, representing the two dataset-specific initializations.
3. Hash ordered state-dict names, shapes, and contiguous tensor bytes using SHA-256.
4. Require exact same-seed hash equality for all six paired reconstructions and different-seed hash inequality for all six tested seeds.
5. Record environment versions, thread count, parameter count, exact hashes, and limitations.

## Interpretation criteria
- Pass: all six same-seed paired hashes match and all six distinct seed hashes differ.
- This demonstrates the shared deterministic initialization rule under the reconstructed CPU implementation. It does not prove archive checkpoints used that exact code revision, nor does it quantify trained-checkpoint similarity.
- A matching initialization across datasets must be represented as a cross-zoo seed-pair relation in lineage manifests. For a strict held-out lineage split, group paired seed IDs across these two datasets or explicitly design a paired-seed experiment and report that dependency.
- Final trained weights can diverge because data and training trajectories differ. No claim of identical trained models is permitted.

## Stop rule
Do not proceed to model-archive download or H1 scoring from this audit alone. First obtain licensed archives and verify actual checkpoint metadata and hashes. No checkpoint deserialization is part of this protocol.

## Upstream sources
- https://github.com/ModelZoos/ModelZooDataset/blob/main/code/zoo_generators/train_zoo_mnist_uniform.py
- https://github.com/ModelZoos/ModelZooDataset/blob/main/code/zoo_generators/train_zoo_f_mnist_uniform.py
- https://github.com/ModelZoos/ModelZooDataset/blob/main/code/model_definitions/def_net.py
- ORIGIN parent audit: `audits/MODELZOO_LINEAGE_LOADER_AUDIT_2026-12-17.md`
