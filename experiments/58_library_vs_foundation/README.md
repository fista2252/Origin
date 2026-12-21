# Exp 58: real model library vs one foundation model

**Question.** Does a library of different public pretrained models, with automatic routing and fusion, beat adapting one strong foundation model, with few labels? This is the open question left after Exp 55–57 (see `docs/NOVELTY_REVIEW_2026-12-19.md`: reuse, dense stacking and scaling are known; library vs one large model at equal compute is not).

**Library (24 frozen timm models).** CNNs (ResNet-18/50, SWSL ResNet-50, DenseNet-121, EfficientNet-B0/B3, MobileNetV3, RegNetY-032, ConvNeXt-T in1k/in22k, Inception-v3, LeViT-256) and transformers (DeiT-S, Swin-T, ViT-S/B AugReg, ViT-B MAE, BEiTv2-B, EVA02-S, CLIP ViT-B OpenAI/LAION, SigLIP ViT-B, DINOv2 ViT-S/B). Supervised, self-supervised and image-text training.

**Targets (6).** DTD textures, EuroSAT satellite, RESISC45 aerial, GTSRB traffic signs, Oxford-IIIT Pets (close to ImageNet, a "near" control), HAM10000 skin lesions (medical; pool = validation split). Pool: up to 40 training images per class; test: up to 2,000 images. Images resized to 224.

**Episodes.** 5, 10 and 25 labelled images per class (a shot is skipped if any class has fewer pool images), 3 draws. Metric: balanced accuracy.

**Methods.** All probes are `RidgeClassifierCV` (alphas 1e-3…1e3) on L2-normalised frozen features.

| Method | What it is |
|---|---|
| `single` | each model alone (24 rows per episode) |
| `oracle_single` | best single model chosen on test labels (upper bound, not a real method) |
| `select_cv` | single model chosen by 5-fold CV accuracy on the support set |
| `select_logme` | single model chosen by LogME (You et al. 2021) |
| `foundation_linear` | fixed foundation model DINOv2 ViT-B/14 + linear probe |
| `foundation_finetune` | DINOv2 ViT-B/14 fully fine-tuned (300 steps, AdamW, lr 1e-5 backbone / 1e-3 head, random-crop aug) |
| `top3_cv_concat` | **ORIGIN routing + fusion:** top 3 models by CV accuracy, concatenated features |
| `top3_logme_concat` | top 3 by LogME, concatenated |
| `all_concat` | all 24 models concatenated |
| `stack_all` | **ORIGIN dense stacking:** ridge over out-of-fold scores of all 24 per-model probes |

`params_m` records the total parameters of the models a method runs at inference (compute proxy).

**Pre-registered gate (fixed before running).** For each dataset, average balanced accuracy over draws and shots. The library method passes if it beats the best of `select_cv`, `foundation_linear` and `foundation_finetune` on **at least 4 of 6 datasets**. Tested separately for `top3_cv_concat` (primary) and `stack_all` (secondary). If both fail, the library adds nothing over picking or adapting one model, and ORIGIN's library claim reduces to model selection.

**Run.** Kaggle 2× T4: see `kaggle/EXP58.md`. Summary: `python analyze.py results.csv`.

**Limitations.** Image only (no cross-modal targets). Most models saw ImageNet-like data, so Pets is not a far target. Fine-tuning hyperparameters are fixed, not tuned per dataset. Parameters, not FLOPs, are the compute proxy.
