# ORIGIN learned shrinkage experiment

The generator receives 32 labeled examples and returns a 45-coefficient readout and an output link, with a frozen donor bank copied into the deployable file. It evaluates eight donor outputs and their 36 quadratic terms, including squares. All features enter one fit, without fitting separate candidate programs, loading a target checkpoint, taking gradient updates on the new task, or reading query labels during generation. Four support-only folds select the identity or tanh output link, then the generator refits with all 32 examples.

The first fit is ordinary ridge. Three further closed-form weighted fits use an iteratively updated diagonal prior to concentrate weights on a few useful features. The learned version multiplies the fixed magnitude-based prior by a factor predicted by a 385-parameter network shared across features. Inputs to that network are the current coefficient magnitude, feature–label correlation, feature–residual correlation, whether a feature is quadratic, and iteration index. Simulated upstream tasks train this network through the linear solve using query prediction loss. They supply support and query labels but no pair or operator metadata. The test task never trains the network.

## Held-out results

There are eight distinct held-out unordered donor pairs, each evaluated under three operators and three seeds (101, 202, 303), for 72 episodes. The per-episode score is the mean squared query error divided by the population variance of the 1,024 query labels. Pair identities are disjoint across upstream training, validation, test and an unused fresh split. The 72 errors are repeated measurements on eight pairs. Settings and checkpoints were selected on validation seed 404 before opening test inputs.

| Donor | Method | Mean NMSE | Sum | Product | Tanh | NMSE ≤ 0.01 | Median CPU generation |
|---|---|---:|---:|---:|---:|---:|---:|
| None | Rational-quadratic kernel ridge | 0.36826 | 0.23368 | 0.57045 | 0.30065 | 0/72 | 0.46 ms |
| Compiled Legendre | Uniform feature ridge | 0.21076 | 0.20347 | 0.21693 | 0.21187 | 0/72 | 3.08 ms |
| Compiled Legendre | Fixed reweighted ridge | 0.001917 | 0.000229 | 0.005331 | 0.000192 | 71/72 | 4.87 ms |
| Compiled Legendre | Learned reweighted ridge | 0.000230 | 0.000204 | 0.000302 | 0.000185 | 72/72 | 6.48 ms |
| Trained MLP | Uniform feature ridge | 0.23320 | 0.22511 | 0.23726 | 0.23725 | 0/72 | 2.25 ms |
| Trained MLP | Fixed reweighted ridge | 0.01248 | 0.008195 | 0.02126 | 0.007975 | 39/72 | 4.38 ms |
| Trained MLP | Learned reweighted ridge | 0.007847 | 0.005924 | 0.01181 | 0.005806 | 59/72 | 6.04 ms |

One fixed-prior product episode scored 0.11931, compared with 0.000216 for the learned method. Excluding that shared episode, the Legendre means are 0.000264 fixed and 0.000231 learned. The learned version had lower error in 67 of the 72 Legendre episodes. On the validation split, the learned/fixed means were 0.000280/0.000308 with Legendre donors and 0.00854/0.01175 with neural donors. The MLP results show greater sensitivity to frozen donor approximation quality, particularly for products.

## Information access and cost

The feature basis deliberately favors the benchmark family. Each frozen donor learns one of the actual primitive functions from its sampled outputs. Quadratic terms and the tanh link encode knowledge of the operator family. The uniform and fixed reweighting controls use the same features and output-link selection. The separate kernel control uses raw input coordinates only, with a fixed rational quadratic kernel, a support-derived length scale and no link selection or upstream preparation. This measures the value of the entire prior, while fixed reweighting isolates the added value of training the shrinkage network.

- Legendre preparation used the compiler's same degree-10 output fit. It took 0.39 seconds with 20,736 input locations and 165,888 scalar donor labels. The frozen bank stores 6,128 floating-point coefficients including zeros, plus the exponents of 766 terms. The matching gate cost 21.73 seconds and adds 385 generation-time parameters.
- The MLP donor cost 6.56 seconds on a GTX 1660 Ti with 16,000 input locations and 128,000 scalar donor labels, plus an independent 2,048-input diagnostic for each donor run. Its matching gate cost 16.93 seconds. Its bank contains 5,000 trainable weights and biases.
- Each gate saw 1,152 upstream episodes using 32 support and the first 48 query labels per episode, a total of 92,160 scalar labels used in the optimization. The common benchmark generator materialized all 1,024 query labels per episode before truncation. These allocation and preprocessing costs are included in gate wall time. Each method used the same 32 scalar labels per evaluated task.
- CPU generation times include support feature extraction, support-fold link choice, and all readout fits. They exclude disk export, fresh process startup and query inference. Timings use one PyTorch CPU thread while the PC was running other experiments. GPU wall times exclude Python/PyTorch startup.
- The standalone Legendre and MLP example files contain 45 additional readout coefficients and one Boolean output link. They are 50,459 and 22,409 bytes, respectively. NumPy-only reload predictions differed from in-memory PyTorch by at most 1.22×10⁻⁶ for Legendre and 1.10×10⁻⁶ for MLP on 1,024 inputs. The generator and training data are unnecessary at inference.

The experiment tests composition from a known feature family and few examples. It gives no evidence for arbitrary architectures, unfamiliar primitive families, or conditions without support labels.

## Reproduction

Keep the sibling `compiler` directory available during generator training and evaluation. The local runs used NumPy 2.5.5 and PyTorch 2.14.1+cu126. Omit `--device cuda` and use `--device cpu` for training without a GPU. Expect runtime and last digits to vary.

```powershell
python run.py --donor mlp --split validation --seeds 404 --name validation
python run.py --donor polynomial --split validation --seeds 404 --name polynomial_validation
python run.py --device cpu --split test --name mlp_test --load validation_upstream.pt
python run.py --device cpu --split test --name polynomial_test --load polynomial_validation_upstream.pt
python inference.py polynomial_test_generated.npz inputs.npy predictions.npy
```

`load_generator(path)` and `generate(donor, gate, x, y)` are the support-only API for independent evaluation. Pass `generate` inputs with shapes `(32, 4)` and `(32, 1)`. Call `export(path, donor, head, intercept, link)` with the returned readout to obtain a standalone file. `inference.py` requires NumPy and input arrays of shape `(n, 4)`. `*_results.csv` holds the episode-level measurements. `*_summary.json` records aggregate measurements and setup costs.
