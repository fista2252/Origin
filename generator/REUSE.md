# Does learned weight reuse help on five-shot digits?

The Opus donor fit digits 0–4 at 99.75% accuracy on 401 separate source rows. Supplying its trained hidden weights to the router resulted in **89.93%** mean accuracy on digits 5–9. The same router built from scratch reached **90.12%**, a calibrated random-feature donor reached **90.04%**, and raw-pixel RBF ridge reached **90.85%**. These results do not establish a benefit from learned weights on this task.

## Primary experiment

The split uses the frozen source archive and row assignments for seed 1931. The donor fits 500 rows labeled 0–4. Every target model sees 25 rows labeled 5–9, five per class. The first target draw uses the frozen 25 support IDs. Twelve additional draws sample from the 475 eligible target rows after excluding the fixed 421-row blind set. All methods share each draw and its 421 evaluation rows. [Frozen splits](benchmarks/splits.json) · [Per-draw metrics and IDs](reuse_results/metrics.json) · [Row-level predictions](reuse_results/predictions.csv)

| Method | Mean accuracy | Median warm build | Median cold build | Median NPZ |
|---|---:|---:|---:|---:|
| Router with trained Opus donor | 89.93% | 5.27 ms | 99.70 ms | 131,796 B |
| Router from scratch | 90.12% | 2.00 ms | 2.00 ms | 135,841 B |
| Router with calibrated random donor | 90.04% | 5.61 ms | 105.87 ms | 136,551 B |
| Opus generator from scratch | 79.13% | 4.48 ms | 4.48 ms | 13,939 B |
| ORIGIN generator from scratch | 86.21% | 11.96 ms | 11.96 ms | 37,788 B |
| Raw-pixel RBF ridge | 90.85% | 3.92 ms | 3.92 ms | 3,205 B |
| Nearest class-mean template | 89.15% | 0.03 ms | 0.03 ms | 967 B |
| Learned patch dictionary + ridge | 90.92% | 0.83 ms | 78.15 ms | 10,627 B |
| Random patch dictionary + ridge | 90.54% | 0.78 ms | 0.94 ms | 10,637 B |
| Fixed cosine patch dictionary + ridge | 91.38% | 0.81 ms | 1.08 ms | 8,168 B |
| Learned patch dictionary + RBF ridge | 90.86% | 2.11 ms | 79.42 ms | 27,993 B |
| Random patch dictionary + RBF ridge | 92.02% | 2.09 ms | 2.25 ms | 28,256 B |
| Fixed cosine patch dictionary + RBF ridge | 92.09% | 2.19 ms | 2.46 ms | 24,690 B |
| Source within-class whitening + RBF ridge | 89.16% | 1.81 ms | 9.95 ms | 36,673 B |

The trained donor router beat scratch routing in 3 draws, tied in 3, and lost in 7. Its mean paired change was −0.18 percentage points, with a 95% draw-bootstrap interval of −0.68 to +0.27. Against the calibrated random donor it changed accuracy by −0.11 points, with an interval of −1.02 to +1.06. Against raw RBF it fell by 0.91 points, with an interval of −1.74 to −0.07. The router selected its weighted union in 10 draws and scratch in 3. The learned patch dictionary with a linear head gained 0.38 points over random patches and fell 0.46 points below fixed cosine patches. Both intervals included zero. With the RBF head, it fell 1.15 and 1.22 points below the random and cosine controls, respectively. The intervals describe variation across support draws on the same blind rows.

The random donor has the trained donor’s width, per-unit weight norm, and approximate source activation quantile. The three patch dictionaries share their size, pooling geometry and target-head search. The learned dictionary fits 24 normalized 4×4 patch filters by spherical clustering on unlabeled source patches. The whitening baseline uses the labeled source within-class covariance. Only target support inputs and labels enter model selection. The router ranks hidden units on the full support labels before applying its closed-form leave-one-out head score. That score measures head performance conditional on the selected features.

## Fresh-blind follow-up

The follow-up adds a translated donor embedding to the fixed cosine representation. It averages donor ReLU responses over shifts of −1, 0 and +1 columns with weights ¼, ½ and ¼, and scales the embedding against the cosine representation using source statistics. For ratio selection, each of the ten pairs of source digits served as a simulated target. The other three source digits supplied the donor. The two source target classes each supplied five support examples and their remaining rows for validation, repeated twice. The selector tried weights 0, 0.25, 0.50, 0.75, 1, 1.5 and 2 with no target-domain scores.

Both real and calibrated random donor channels selected **zero weight**. The resulting fixed cosine model scored **90.48%**, compared with **87.07%** for raw-pixel RBF across 12 new 25-example draws and 232 fixed blind rows. Those 232 rows were absent from every primary run, including as support. The +3.41-point paired difference had a draw-bootstrap interval of +1.19 to +6.29 points and was attributable to the fixed patch representation. That model occupied a median 24,590 bytes. Its median build was about 2 ms warm and 2.3 ms cold after the recipe was selected. The one-time episodic selection costs are recorded separately. [Fresh-blind metrics and IDs](reuse_results/followup.json) · [Fresh-blind predictions](reuse_results/followup_predictions.csv)

## Reproduce and load

Run from the folder containing this file with Python, NumPy, and SciPy installed.

```sh
python reuse.py
python reuse.py --followup
```

Warm build time uses prepared donor or dictionary arrays. Cold build time adds the time to prepare them from the source rows or initialize fixed arrays. Timings exclude file I/O, model serialization, and the separate follow-up recipe search. The raw metrics include single-row and 128-row inference latency. Models were generated without gradient updates.

Each primary export uses the frozen support draw. The follow-up exports use the first of its 12 draws. The benchmark reloads each export with pickle disabled and verifies that all blind scores agree with in-memory scores. Standalone inference takes raw row-major 64-pixel rows with values from 0 to 16. The five output columns represent digits 5–9, except for `opus_source_donor.npz`, whose columns represent 0–4.

```python
import numpy as np
import opus_router
import reuse_engine

x = np.loadtxt("benchmarks/digits_transfer_blind.csv", delimiter=",", skiprows=1)[:, :64]

with np.load("reuse_results/router_donor.npz", allow_pickle=False) as archive:
    router_digits = opus_router.predict(dict(archive), x).argmax(axis=1) + 5

with np.load("reuse_results/fourier_patch_rbf.npz", allow_pickle=False) as archive:
    patch_digits = reuse_engine.predict(dict(archive), x).argmax(axis=1) + 5
```
