# Video generation with reusable motion weights

Six standalone models generate 48 RGB frames of a handwritten glyph in motion from a 14-value Gaussian latent. Each model assembles an existing digit-and-style decoder with a learned trajectory update. All six requested appearance and motion combinations were held out from the motion fit. They use no target-specific optimization.

![Animated contact sheet of the six generated clips](results/motion_study.gif)

The animation shows the first draw from a separate preview seed for each graph. The display adds labels, a timeline and interpolation for enlargement. The native generated clip is 64 × 64 per frame. The raw preview frames and centers are in `results/preview_arrays.npz`.

## Experimental design

Six appearance donors came from the companion digit experiment. Their glyph decoders remained frozen. The appearance label identifies a digit and a style. Each appearance was assigned to two of three simulated motion families for source fitting, with the third combination held out. Each of the twelve admitted cells contributed 42 independently sampled trajectories, giving 168 source trajectories per motion family. The motion fit consumes labeled center tracks only. The appearance assignment defines the split and has no effect on the simulated dynamics.

The simulator uses discrete restoring force and velocity coupling, with nonlinear radial stiffness and speed drag. The learner converts pairs of labeled centers into per-frame velocities, then uses ridge regression to fit the next velocity for each family. Its seven features are the current two center coordinates, two velocities, two cubed center coordinates and a constant. Each family uses 14 fitted coefficients. The prior feature choice includes cubic terms, and the learner receives no simulator matrices. The two baselines are constant velocity and one pooled motion fit that uses the same feature basis and all admitted tracks. Every method gets the same initial center and velocity on each held-out draw.

For each fixed model, the compiler installs the donor's learned glyph decoder and its motion family's fitted update in one TorchScript file. Given a float32 tensor of shape `[N, 14]`, the first 10 values decode one 8 × 8 RGB glyph per clip. The last four values specify the initial center and velocity after a fixed `tanh` bounding transform. The recurrence rolls these states forward, and a hand-specified bilinear renderer places each glyph at its predicted center on a dark background. The result is `[N, 48, 64, 64, 3]` float RGB in `[0, 1]`. The exported graphs need no donor file, simulator or source dataset at inference.

## Held-out results

The run used 24 new latent draws in each of six withheld cells. The table reports equal-weight means of the six cell-level RMSEs across 144 clips. Center RMSE is the root mean squared Euclidean center distance in pixels. Pixel metrics are on the 0–1 RGB scale. The foreground metric uses the union of predicted and reference pixels that depart from the background by more than 0.04 in any channel. Reference frames apply the same renderer and same glyph latent to the simulator's target center track, so the comparison isolates motion. Constant velocity can carry the glyph outside the frame, as the renderer uses a fixed canvas.

| Motion method | Center RMSE, px | Final center RMSE, px | RGB RMSE | Foreground RGB RMSE |
| --- | ---: | ---: | ---: | ---: |
| Assembled family weights | 0.291 | 0.286 | 0.00557 | 0.02553 |
| Pooled motion fit | 5.049 | 7.005 | 0.05129 | 0.20603 |
| Constant velocity | 31.332 | 52.868 | 0.06461 | 0.24561 |

On Windows with two CPU threads, the three source ridge fits took 3.77 ms in total after trajectory simulation. Across graphs, median donor load was 1.80 ms, weight and renderer assembly was 0.20 ms, TorchScript serialization was 10.27 ms, and warm inference for one 48-frame clip was 6.32 ms. The timings are separate stages. They omit the earlier appearance training and give no estimate of a speedup over training an end-to-end video model. All 144 test clips matched the in-memory graphs exactly when reloaded. An isolated Python invocation also drew three new clips using one saved model and the standalone CLI.

The experiment uses prescribed motion families, observable two-dimensional centers, a fixed low-resolution renderer and fixed glyph identity across time. Its results measure composition and rollout in that controlled setting.

## Reproduce

Run from this directory with Python, NumPy and a CPU-capable PyTorch installation. The presentation command also uses Pillow. By default the fit reads `../generation/confirmed/weights`. Use `--donors` to set another directory containing the same six files. The raw metrics record the exact model split, seed, donor checksums and per-model timings. TorchScript issued a deprecation warning in the tested runtime.

```powershell
python experiment.py --output reproduced
python presentation.py reproduced/preview_arrays.npz reproduced/motion_study
python -I video.py reproduced/weights/digit2_styleA_orbit.pt sample.npy --seed 961 --count 3
```

`sample.npy` stores unsigned 8-bit RGB clips with shape `[3, 48, 64, 64, 3]`. The exported models and recorded run are under `results/`.
