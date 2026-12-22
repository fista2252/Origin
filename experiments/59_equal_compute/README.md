# Exp 59 — library vs fine-tuning the models it selects

**Question:** Exp 58's library (top-3 CV routing over 24 frozen models plus a linear head) beat fine-tuned DINOv2-B. But the library mostly selects CLIP, SigLIP and BEiTv2, not DINOv2, so the fine-tuning baseline may simply have been the wrong model. Does the library still win when we fine-tune **the models it chose**, including an ensemble that runs the **same 3 models at inference**?

## Design

- **Episodes:** identical to Exp 58 (6 datasets × 5/10/25 shots × 3 draws = 54).
- **Data:** `prep` reuses Exp 58's code and seeds, so pools, test sets and support sets are the same.
- **Library rows:** taken unchanged from `experiments/58_library_vs_foundation/results.csv`.
- **Jobs:** 162, one for each of the 3 models `top3_cv_concat` chose in each episode.
- **Fine-tuning recipe (Exp 58's):** AdamW; lr 1e-5 for the backbone and 1e-3 for the head; 300 steps; batch 32; random-resized crop; AMP.

**New methods:**
- `ft_selected`: the fine-tuned CV-selected model (rank 0, the same model as Exp 58 `select_cv`). One model at inference.
- `ft_top3_ensemble`: the mean softmax of the 3 fine-tuned models. Same inference cost as the library.

**Integrity check (I0):** each job first re-scores the frozen linear probe of its model and compares it with the Exp 58 `single` row.
- Pass: within 0.01 balanced accuracy in at least 95% of jobs.
- If I0 fails, the data or episodes differ, and the results are void.

## Pre-registered gates

The library method is `top3_cv_concat`. Metric: balanced accuracy, averaged over shots and draws per dataset.

| Gate | Pass condition | Meaning |
|---|---|---|
| **G1** | Library beats `ft_top3_ensemble` on ≥ 4/6 datasets | Wins at equal inference cost |
| G2 | Library beats `ft_selected` on ≥ 4/6 datasets | Wins against the right single fine-tuned model |
| G3 | At 5 shots, library beats `ft_top3_ensemble` in ≥ 12/18 episodes | Wins where Exp 58 suggested the edge is |

How to read the outcomes:
- **G1 passes:** the Exp 58 result is real. A frozen library with a linear head beats fine-tuning the same models, and costs much less to train (no backprop, about 3 × 120 s less GPU time per task).
- **G1 fails, G3 passes:** the library is the better choice only in the very-few-label regime.
- **G1 and G3 fail:** Exp 58's win came from a weak baseline. The library's value is then **model selection** (which models to fine-tune), not replacing fine-tuning.

## Run

- **Kaggle:** see `kaggle/EXP59.md`. Expect about 3.5 hours on 2 × T4.
- **Analysis:** `python analyze.py`. It reads the Exp 58 results, `results_combo.csv` and `results_ft.csv`.

**Limits:**
- One fine-tuning recipe for all models, which was tuned for ViT-B.
- 3 draws per cell.
- Image only.
- Fine-tuning hyperparameters are not tuned per model, so this gives fine-tuning no per-model advantage.
