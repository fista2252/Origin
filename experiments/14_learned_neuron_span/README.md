# ORIGIN-Span — learned-neuron transport

15 December 2026. **Negative result; review only.** Four stratified split seeds, 10 target digit pairs each, two lossy input shifts (central occlusion and Gaussian blur). Each split fits 30 independently initialized 24-unit ReLU networks (10 target anchors, 10 related donors and 10 synthetic waveform donors). Auxiliary corrupted checkpoints share their own clean network's neuron lineage. Target conditions are not used in construction; scratch and fine-tuned references receive target-condition training examples afterward. 80 target cases, 12 methods, 960 measured rows. Not the strict original H1: the target semantic anchor is supplied.

| Method | Mean balanced accuracy | Mean logistic loss |
|---|---:|---:|
| Scratch on corrupted inputs | 99.16% | .031668 |
| Fine-tune on corrupted inputs | 99.02% | .030390 |
| Nearest-neuron residual retrieval, coverage-selected | 90.25% | .332228 |
| Unchanged clean anchor | 89.02% | .376962 |
| Mean residual, coverage-selected | 89.19% | .379344 |
| All mixed donors | 85.48% | .543060 |
| All related donors | 84.54% | .617525 |
| Mixed nearest-bank selection | 81.60% | .768611 |
| Mixed random selection | 78.14% | .926992 |
| Related random selection | 78.28% | .966562 |
| Mixed coverage selection | 77.29% | 1.168531 |
| Shuffled residuals, coverage-selected | 79.22% | 1.293031 |

Lower loss is better. Coverage failed the frozen acceptance criterion, beating random mixed/related in only 1/4 split means each and nearest-bank in 2/4. It selected one waveform donor per target on average, yet beat the unchanged anchor on only 19/80 paired cases by loss. Retrieval beat the anchor on 41/80, but worsened blur mean loss (.153241 vs .133755); its aggregate benefit is not reliable across conditions. There is no evidence that increasing geometric coverage of canonical neuron coordinates improves transfer. This does not identify the causal failure mechanism; source adaptation alignment, regularization, and mismatch of learned features are plausible factors. Source selection median 8.05 ms (including linear head transport), vs 8.24 ms per fine-tuned reference averaged over a batched fit; not a matched lifecycle comparison.

Three focused tests passed. Four predetermined NPZ exports reproduced saved logits exactly in a separate process. Export weights and probes are in the companion ZIP, not required to rerun training. Frozen hashes checked after scoring. Reproduce with `python -m pip install -r requirements.txt`, `python -m unittest test_span -v`, then `python run.py 4601` (repeat 4607,4613,4619), `python replay.py`. Raw per-seed rows are authoritative; aggregate CSV is a convenience. CPU only; Python 3.13, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, PyTorch 2.10.0. Locally frozen, not externally preregistered. Same digit dataset across splits; waveform proxy is not real audio. No full parent suite or lifecycle test. Do not merge as a positive result.
