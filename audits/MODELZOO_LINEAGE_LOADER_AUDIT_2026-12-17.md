# Model Zoo lineage and loader audit

Date: 2026-12-17

Scope: static source audit of the public `ModelZoos/ModelZooDataset` repository and its published loader/generator code. This is a provenance/readiness audit, **not** a downloaded-data inspection, model replay, training run, or H1 result.

## Decision

**The Model Zoo dataset is a more promising real-checkpoint route than relying only on the 44.8 MB SANE CIFAR-10 smoke-test sample.** Its repository publishes raw checkpoint zoos, training-result metadata, model configurations, and loader code. The source structure appears to preserve individual Ray Tune trial directories as model-run units, with epoch checkpoints nested inside each run.

That is enough to define a defensible lineage-audit procedure. It is **not** enough to certify any specific archive's actual lineage count until the archive is downloaded, hashed, and its per-run metadata is inspected.

## Source facts observed

Repository: https://github.com/ModelZoos/ModelZooDataset

Files inspected:
- `README.md`
- `code/checkpoints_to_datasets/dataset_base.py`
- `code/checkpoints_to_datasets/dataset_auxiliaries.py`
- `code/model_definitions/def_NN_experiment.py`
- `code/zoo_generators/train_zoo_cifar10_small_uniform.py`

The README states:
- The dataset is published under CC-BY 4.0.
- It provides raw checkpoint zoos and preprocessed PyTorch datasets.
- Raw model runs include per-epoch checkpoint states and performance metadata.
- `index_dict.json` maps vectorized weight coordinates to original model structure.
- The stated aggregate is 50,360 unique models and 2,585,360 model states, based on six image datasets; the current DOI table lists additional dataset entries, so aggregate counts and current collection contents should not be assumed to be perfectly synchronized.
- Each dataset zoo is separately hosted, which makes a small, controlled first archive feasible.

The CIFAR-10 small uniform generator inspected here:
- Uses `tune.grid_search(list(range(1, 1001)))` for model seeds.
- Fixes the dataset construction seed at 42.
- Uses a common CNN configuration and training recipe within that zoo.
- Writes Ray Tune trial directories, `config.json`, and per-trial `result.json` records.
- Saves checkpoints at each configured output epoch.

This is useful because independent initialization/training seeds can define candidate model-run lineages while keeping the dataset and architecture fixed. The inspected model wrapper calls `torch.manual_seed(seed)` and `np.random.seed(seed)` before constructing the model, and the MNIST/Fashion-MNIST scripts reuse the same seed range. This creates a testable opportunity for paired initializations across the two zoos: verify whether same-seed initial checkpoint hashes match before assuming they do. It does **not** provide independent datasets or independent task families.

## Loader-level lineage finding

In `ModelDatasetBase.__init__`:

1. Each immediate child directory under the supplied zoo root is added to `path_list`.
2. The optional train/validation/test split is applied to `path_list` **before** iterating over the requested epochs.
3. The loader then iterates over each selected run directory and each requested epoch.
4. Each checkpoint label includes the run directory path and epoch.
5. Per-run properties are read from that directory's `result.json`; configuration properties can be requested from the recorded result/config object.

Consequently, for the expected raw Ray Tune directory layout, all selected epochs from one run directory remain in the same split. This is a positive design property: the built-in path split does not intentionally scatter snapshots from one run across train and test.

However, the built-in split is not sufficient as the confirmatory ORIGIN split because:
- It is a shuffled fractional split, not a frozen manifest of trial IDs.
- It does not explicitly stratify or group by dataset, architecture/configuration, or training lineage.
- It assumes one immediate child directory is one independent run. Duplicate exports, resumed runs, copied directories, or multiple directories from the same underlying training run must be detected from metadata and hashes.
- Selecting multiple epochs creates correlated observations. For primary H1 training, use one predeclared epoch per run, or treat all epochs as one grouped trajectory and never count them as independent models.
- The loader's metadata path reads `result.json` by epoch-index offset. The exact record-to-checkpoint mapping must be verified against the downloaded archive before using its metrics.

## Important safety/reproducibility issue

The published loader calls `torch.load(...)` on checkpoint files without an explicit `weights_only=True` argument. Do not run the repository's loader blindly on untrusted pickle-based artifacts. First inspect archive members and metadata without deserializing checkpoint payloads. If the archive uses ordinary tensor state dictionaries, use a constrained, offline loader with safe weights-only deserialization where supported; otherwise isolate the conversion process and never execute archive-supplied Python or remote code.

## Recommended candidate design

Start with MNIST and Fashion-MNIST CNN-s, whose inspected generator scripts specify the same visible CNN settings (one input channel, tanh, zero dropout, uniform initialization, batch size 10, 50 epochs, learning rate 3e-4, weight decay 0, seeds 1–1000, dataset seed 42). USPS is a possible third zoo, but its script uses a different weight decay (1e-3), so it should be a separate matched-configuration stratum or explicitly harmonized rather than silently pooled. The inspected CNN constructor has a fixed 10-output final linear layer; the generator scripts' differing `model::o_dim` values are not visibly consumed by that constructor, so confirm actual tensor shapes from archive metadata/checkpoints before declaring compatibility. A matching architecture label is not sufficient if parameter shapes or preprocessing differ.

For every candidate checkpoint, build a manifest with at least:
- dataset/zoo DOI and exact archive version;
- archive SHA-256 and published checksum;
- zoo/configuration identifier;
- trial directory name and Ray Tune `trial_id`;
- recorded model seed and dataset seed;
- architecture/config hash;
- optimizer and training hyperparameters;
- checkpoint epoch and checkpoint file hash;
- run-level lineage group;
- training/validation/test data provenance and preprocessing;
- license and any restrictions.

Lineage unit: **underlying training run**, not checkpoint file, epoch, or vectorized sample row.

Proposed pilot eligibility gate:
- At least 5 distinct source training-run lineages per included source zoo/configuration.
- At least 3 held-out target training-run lineages for each evaluated target condition.
- No lineage, epoch snapshot, or duplicate checkpoint hash shared across source and target partitions.
- Same architecture and tensor layout for direct weight-space comparisons; otherwise use a separately specified architecture-aware method and do not pool incompatible vectors.
- Freeze the complete split manifest and hashes before any held-out functional scores are computed.

The 5/3 counts are a minimum pilot floor, not a claim of adequate power for a broad generalization result. More lineages and multiple independently generated zoos/configurations are preferable.

## Strict H1 information boundary

For an H1 arm, the generator may see only the permitted source checkpoint population and the predeclared task/architecture descriptor. It must not see:
- target-family checkpoint weights or target-family anchor models;
- target examples, labels, logits, or generated target calibration queries;
- target gradients, target-head fitting, or post-generation refinement.

Keep adaptation, fine-tuning, pruning, and distillation as separately named arms. A target-trained model can be an upper bound, but cannot be counted as strict H1.

Required baselines:
1. nearest source checkpoint retrieval;
2. aligned mean/interpolation where alignment is valid;
3. PCA or ridge/statistical weight reconstruction;
4. homogeneous source-population generator;
5. heterogeneous source-population generator;
6. the closest documented SANE/MultiZoo-SANE protocol, reproduced under its own information regime;
7. target-trained reference as an explicitly privileged upper bound.

Report functional quality, parameter/functional novelty, source-retrieval similarity, model size, training/inference time, peak RAM, and full lifecycle costs separately.

## Next bounded action

1. Select one small raw Model Zoo archive and inspect its public DOI metadata, size, license, and checksum.
2. Download only that archive in an environment with public-download access; verify its checksum before extraction.
3. Inventory ZIP/TAR paths and JSON metadata without loading checkpoint payloads.
4. Determine whether each run directory maps to one unique trial ID/seed and whether duplicates or resumed runs exist.
5. Produce a hashed run-level lineage manifest and shape/config compatibility report.
6. Stop before H1 scoring if the required lineage counts or provenance fields are missing.

No benchmark scores should be produced until this gate passes.

## Limitations of this audit

- No archive was downloaded or checksum verified.
- No checkpoint payload was deserialized.
- No actual lineage count was measured.
- No model was trained, generated, or evaluated.
- The static source audit does not independently validate the dataset's stated aggregate model counts.
- No paid compute, private data, main-branch write, merge, force-push, or branch deletion occurred.

## Source references

- Model Zoo dataset and license: https://github.com/ModelZoos/ModelZooDataset
- Loader: https://github.com/ModelZoos/ModelZooDataset/blob/main/code/checkpoints_to_datasets/dataset_base.py
- Dataset auxiliaries: https://github.com/ModelZoos/ModelZooDataset/blob/main/code/checkpoints_to_datasets/dataset_auxiliaries.py
- Training wrapper: https://github.com/ModelZoos/ModelZooDataset/blob/main/code/model_definitions/def_NN_experiment.py
- CIFAR-10 small uniform generator: https://github.com/ModelZoos/ModelZooDataset/blob/main/code/zoo_generators/train_zoo_cifar10_small_uniform.py
- MNIST generator: https://github.com/ModelZoos/ModelZooDataset/blob/main/code/zoo_generators/train_zoo_mnist_uniform.py
- Fashion-MNIST generator: https://github.com/ModelZoos/ModelZooDataset/blob/main/code/zoo_generators/train_zoo_f_mnist_uniform.py
- USPS generator: https://github.com/ModelZoos/ModelZooDataset/blob/main/code/zoo_generators/train_zoo_usps_uniform.py
- Model and seed construction: https://github.com/ModelZoos/ModelZooDataset/blob/main/code/model_definitions/def_net.py
- SANE rapid-evaluation sample readiness audit in ORIGIN: `research/cifar10-sample-readiness-audit`
- ORIGIN strict H1 prior-art boundary: `research/h1-prior-art-modelzoo-audit`
