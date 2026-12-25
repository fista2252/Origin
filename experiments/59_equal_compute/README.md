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

## Results (Kaggle 2× T4, 162 jobs, 54/54 episodes, 22 December 2026)

**I0 integrity: PASS.** The re-scored linear probe matches Exp 58 within 0.01 in 162/162 jobs (max difference 0.0006).

Mean balanced accuracy over shots and draws:

| Dataset | select_cv | DINOv2 linear | DINOv2 fine-tune | ft_selected | **ft_top3_ensemble** | library (top3_cv_concat) |
|---|---|---|---|---|---|---|
| DTD | .737 | .713 | .716 | .749 | **.770** | .752 |
| EuroSAT | .866 | .825 | .850 | .822 | **.894** | .889 |
| GTSRB | .766 | .453 | .810 | .926 | **.945** | .794 |
| Pets | .912 | .923 | .911 | .890 | .928 | **.934** |
| RESISC45 | .853 | .767 | .820 | .866 | **.891** | .874 |
| Skin | .543 | .512 | .564 | .574 | **.613** | .580 |
| **Mean** | .780 | .699 | .778 | .804 | **.840** | .804 |

| Shots | ft_selected | ft_top3_ensemble | library | library wins vs ensemble |
|---|---|---|---|---|
| 5 | .728 | **.785** | .751 | 6/18 |
| 10 | .814 | **.844** | .803 | 2/18 |
| 25 | .871 | **.892** | .858 | 1/18 |

| Gate | Result |
|---|---|
| **G1** library beats ft_top3_ensemble on ≥ 4/6 datasets | **FAIL**, 1/6 (Pets only) |
| G2 library beats ft_selected on ≥ 4/6 datasets | PASS, 5/6. The means tie at .804 because of a large loss on GTSRB. |
| G3 at 5 shots, library beats ft_top3_ensemble in ≥ 12/18 episodes | **FAIL**, 6/18 |

**Verdict: NEG.** G1 and G3 both fail, so the reading fixed before the run applies: Exp 58's win over fine-tuning came from a weak baseline. At equal inference cost, fine-tuning the same 3 models beats the frozen library by 3 to 4 points at every shot count. The library still trains far more cheaply (ridge heads only, against 3 × about 78 s of T4 time per task).

**Not shown:** that the library's *selection* causes the .840. Averaging any 3 good fine-tuned models might do as well, and this run has no such control. The deciding test is a fixed trio (DINOv2, CLIP, SigLIP), fine-tuned and averaged on the same 54 episodes.
