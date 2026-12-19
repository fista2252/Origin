# ORIGIN large research batch: SFS-015–018

The queue now contains four larger experiments. Each has its own research branch and writes only to an `origin_results/` directory. The runner collects that directory only, avoiding the previous duplication of historical CSVs and reports.

| Experiment | Branch | Workload |
|---|---|---|
| SFS-015 | `research/sfs-015-automatic-dictionary-discovery` | 30 seeds; 120 source functions/seed; PCA, dictionary learning, NMF, random, polynomial and RBF |
| SFS-016 | `research/sfs-016-source-target-distance` | 32 seeds × 5 source/target family-overlap levels × 3 source-library sizes |
| SFS-017 | `research/sfs-017-unseen-composition-depth` | 32 seeds × 5 composition depths; held-out compositions |
| SFS-018 | `research/sfs-018-neural-weight-subspace` | 30 seeds; ten one-vs-rest MLP donors; held-out donor reconstruction and functional evaluation |

## Run

Use the existing Kaggle notebook bootstrap cell from `NOTEBOOK_CELL.md`. It fetches the latest runner and queue from this branch. The notebook must have the `ORIGIN_GH_TOKEN` Kaggle Secret attached, and Internet access must work.

## Scientific caveats

- SFS-015–017 are synthetic 1-D function experiments. They investigate representation transfer and composition, not neural-network weight generation.
- SFS-018 uses real trained MLP weights from the sklearn digits dataset. It tests reconstruction of a held-out task model from other aligned one-vs-rest task models. It is a first weight-space pilot, not evidence of a universal neural substrate.
- SFS-018 reports balanced accuracy and ROC AUC because the binary one-vs-rest tasks are imbalanced.
- All scripts are CPU-capable. They may take materially longer than the earlier SFS batch. The runner executes batches sequentially to avoid multiplying memory pressure.
- These scripts have been committed but have not yet been executed in Kaggle. Do not describe their hypotheses as results until the output branch exists and the metrics are independently inspected.

Each result bundle records the exact source commit for reproducibility. Results are published to a new `results/kaggle-<timestamp>` branch; `main` is not modified.
