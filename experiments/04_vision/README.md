# ORIGIN-Vision: small-model composition pilot

## Question
Can a new detector be constructed from separately trained image-task networks without optimizing a joint detector? Can parameter averaging or a shared backbone preserve the specialists' functions? This is an exploratory composition and representation-transfer experiment, not a trained universal weight generator.

## Data and setup
Scikit-learn's bundled handwritten digits (1,797 original 8×8 grayscale images). Stratified split by original image ID (random_state=42): 1,257 training and 540 test originals, two placements per original per seed. Each image is resized to 6–10 pixels, translated onto a 16×16 canvas, and perturbed with Gaussian noise (std 0.035). Foreground masks are thresholded at 0.20 before noise; tight mask bounding boxes define localization labels. Exactly one digit in each image, no empty or multi-object scenes. Same source image training pool for all specialists; each has a different supervision objective. The fixed split is shared across three seeds; augmentation and model seeds vary. The test set is used for evaluation only. No external download or paid compute.

Tiny CNN: two convolutional layers (8 and 16 channels), ReLU, max pooling, a 48-unit hidden layer, and task-specific heads. Train using Adam (0.003), batch size 128, 12 epochs per specialist. Classification cross entropy, localization MSE scaled by 10, segmentation binary cross entropy with positive class weight 3. Joint model trains classification and localization jointly. The random and one-epoch localization checkpoints serve as quality controls. Common initialization for the main specialists, independent localization checkpoint as an additional check.

## Methods
- Parallel composition: keep classification and localization networks intact in a single PyTorch module with two branches. No new learning or image data during assembly.
- Recognition + segmentation: convert mask prediction to tight box at threshold 0.5. No training during assembly.
- Three-expert average: combine segmentation-derived and localization-predicted boxes equally.
- Naive average: average the two trunks at 50/50, retaining heads; aligned average first performs layerwise cosine Hungarian matching of hidden filters/units and consistently permutes downstream weights. No examples needed. First-layer-only merge shares averaged first convolution but preserves remaining specialists.
- Follow-up: 24-epoch narrow joint model (optimizer restarted at epoch 12), and 24-epoch wide joint model (96-unit hidden layer, similar total parameter count as parallel pair). Not exact FLOP matches; total data processing and model capacity differ.
- Frozen shared trunk: reuse segmentation, recognition, localization or random checkpoint trunk; fit separate new classification and localization heads with source image labels for 24 epochs each, then assemble heads with no detector training. This is NOT strict weights-only learning because head preparation uses labeled images. It tests feature reuse, not generation of weights from unrelated tasks alone.

## Results
All numbers are means over three seeds. Detection@50/75 = correct digit class AND IoU >= 0.50/0.75, as a fraction of all test images. Not standard multi-object mAP. No model selection by test score was performed; follow-up was exploratory after initial pilot. No confidence intervals claimed; only three seeds on one split.

### results.json

| Method | Class acc. | Mean IoU | Det@50 | Det@75 | Parameters |
|---|---:|---:|---:|---:|---:|
| joint_trained | 0.4963 | 0.6775 | 0.4667 | 0.1728 | 14270 |
| parallel_specialists | 0.6460 | 0.7866 | 0.6410 | 0.4790 | 27854 |
| parallel_independent | 0.6460 | 0.7803 | 0.6410 | 0.4611 | 27854 |
| random_localizer | 0.6460 | 0.0000 | 0.0000 | 0.0000 | 27854 |
| early_localizer | 0.6460 | 0.3081 | 0.0914 | 0.0028 | 27854 |
| classification_plus_segmentation | 0.6460 | 0.8128 | 0.6435 | 0.4852 | 40202 |
| three_expert_box_average | 0.6460 | 0.8011 | 0.6429 | 0.5040 | 53982 |
| naive_merge_shared_init | 0.1858 | 0.2774 | 0.0173 | 0.0009 | 14270 |
| aligned_merge_shared_init | 0.1858 | 0.3797 | 0.0515 | 0.0022 | 14270 |
| first_layer_merge_shared_init | 0.4568 | 0.6910 | 0.3886 | 0.1608 | 27774 |
| naive_merge_independent | 0.1895 | 0.1431 | 0.0022 | 0.0000 | 14270 |
| aligned_merge_independent | 0.1398 | 0.3924 | 0.0315 | 0.0019 | 14270 |
| first_layer_merge_independent | 0.1944 | 0.6342 | 0.1565 | 0.0395 | 27774 |

Logged runtime: 15.80 seconds (completed runs; extension was interrupted after two seeds and resumed; partial third-seed attempt excluded).

### extension_results.json

| Method | Class acc. | Mean IoU | Det@50 | Det@75 | Parameters |
|---|---:|---:|---:|---:|---:|
| joint_24_epochs | 0.6707 | 0.6957 | 0.6367 | 0.2478 | 14270 |
| wide_joint_24_epochs | 0.7272 | 0.7244 | 0.7071 | 0.3358 | 27278 |
| shared_segmentation | 0.1682 | 0.6888 | 0.1574 | 0.0546 | 14270 |
| shared_recognition | 0.6775 | 0.6083 | 0.5562 | 0.1398 | 14270 |
| shared_localization | 0.1225 | 0.7802 | 0.1216 | 0.0772 | 14270 |
| shared_random | 0.1373 | 0.3227 | 0.0309 | 0.0031 | 14270 |

Logged runtime: 33.84 seconds (completed runs; extension was interrupted after two seeds and resumed; partial third-seed attempt excluded).

## Interpretation
Parallel specialists preserve the original functions and deliver 64.1% detection@50, independent of initialization. Segmentation-to-box is an additional usable path. Full trunk averaging fails badly despite weight alignment. Early-layer sharing partially preserves performance but saves only 80 parameters. A stronger wide jointly trained detector achieves 70.7% detection@50 versus 64.1% for parallel composition, while parallel specialists achieve 47.9% detection@75 versus 33.6% for wide joint. These are different accuracy tradeoffs, not a clear overall win. The compact recognition-derived trunk obtains 55.6% detection@50 compared with 3.1% for random frozen features, but requires supervised head training. Segmentation/localization features are much less useful for recognizing digit identity than recognition features. No evidence here of universal weight-only generation, novel automatic composition, or generalization to real-world detection. The strongest zero-training detector is a manually specified modular composition baseline, not a learned ORIGIN architecture. A simple image threshold baseline was not tested; background is artificially easy. Need real multi-object datasets, no-object images, stronger detector baselines, held-out domains and independent splits, learned assembly without target labels, parameter/compute matching, and latency measurement.

## Reproduce
Python 3 with torch, numpy, scipy, scikit-learn. CPU is sufficient. Tested torch 2.10.0+cpu, sklearn 1.8.0. From this directory:

```bash
pip install torch numpy scipy scikit-learn
python -m unittest -v
python vision.py --seeds 3 --epochs 12
python extension.py
```

`extension.py` resumes from `extension_results.json` if present. To rerun cleanly, remove that JSON first (and optionally its saved shared checkpoints). Raw metrics are in the two JSON files; source model state dicts and assembled frozen-trunk state dicts are included. Six automated tests pass (alignment function preservation, parallel composition preservation, mask boxes, IoU, and shared-trunk exact assembly/reject mismatches). CPU timings are not benchmarks of the user's physical GTX 1660 Ti. No cloud investment recommended.


**Archive note:** Any mentioned generated checkpoints, binary arrays or execution logs are outputs of the historical scripts and are not included. Regenerate as necessary using the source code.
