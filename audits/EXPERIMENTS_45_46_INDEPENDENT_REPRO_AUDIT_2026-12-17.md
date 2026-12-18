# Independent reproducibility audit: Experiments 45–46

Date: 2026-12-17
Branch: `research/45-46-independent-repro-audit`
Base: `research/codex-handoff-45-46`
Scope: independent CPU micro-reproduction of the three committed circuit unit tests, plus source/protocol/artifact availability audit. This is not a reproduction of the four-seed benchmark or its aggregate table.

## Decision summary

The three focused mathematical/software checks in `test_circuit.py` were independently mirrored and passed on CPU:
- exact zero-bias ReLU Gaussian Gram entries;
- exact unrolling of the specified 1-channel 3x3 convolution + ReLU + 2x2 average-pool + linear head into a dense one-hidden-layer ReLU network;
- zero residual for the deliberately redundant two-of-three-unit subset example.

This supports the local identities exercised by those tests. It does **not** independently reproduce Experiments 45–46's 144 result rows, reported means, split behavior, or exported models. The raw CSVs, JSON checks, NPZ exports and accompanying ZIP described by the README are not present in the GitHub branch tree. The repository reproduction guide explicitly says those outputs are in a companion ZIP supplied in chat. Without that ZIP, the full result table cannot be independently re-aggregated here.

The reported overall quality gate remains **FAILED** according to the experiment README: analytic selection improves logit NMSE over magnitude and uniform-noise controls in both architectures, but the CNN's reported balanced accuracy retention is below the frozen 95% requirement. Do not promote the MLP-only result into an overall pass.

## Frozen source/protocol inspected

Branch: `research/codex-handoff-45-46`

- `experiments/45_46_circuit_analysis/PROTOCOL.md`
- `experiments/45_46_circuit_analysis/README.md`
- `experiments/45_46_circuit_analysis/REPRODUCE.md`
- `experiments/45_46_circuit_analysis/FREEZE.sha256`
- `experiments/45_46_circuit_analysis/circuit.py`
- `experiments/45_46_circuit_analysis/run.py`
- `experiments/45_46_circuit_analysis/test_circuit.py`
- `experiments/45_46_circuit_analysis/replay.py`
- `experiments/45_46_circuit_analysis/requirements.txt`

The branch tree contains the nine source/protocol files above, but no `rows_*.csv`, `checks_*.json`, `export_*.npz`, `probe_*.npz`, or companion ZIP. The README states the full raw evidence is in a chat-supplied archive; that archive was not available to this audit. The five SHA-256 entries in `FREEZE.sha256` were inspected but could not be independently checked against downloaded files in this execution. Git blob IDs are not substitutes for those SHA-256 digests.

## Independent CPU checks

The three assertions from `test_circuit.py` were manually mirrored from the committed source into this execution environment and run against the corresponding committed algorithms. This was not an invocation of the repository's test runner or an import of files from a local clone; therefore classify it as an independent mathematical micro-reproduction, not a full software reproduction.

Environment:
- Python 3.13.5
- NumPy 2.3.5
- SciPy 1.17.0
- PyTorch 2.10.0+cpu
- no GPU, paid compute, remote code, or external downloads
- small deterministic tensors only; no benchmark training/scoring

| Check | Result | Measurement |
|---|---|---:|
| ReLU Gaussian Gram closed-form entries | PASS | 4/4 expected entries within 1e-12 |
| CNN-to-dense exact compilation | PASS | `np.allclose` at atol=rtol=1e-12 |
| Redundant subset fit | PASS | analytic residual = 0.0; required <1e-8 |

These are software/math checks, not independent task-level performance results. No digits labels, train/test split, model training, compression selection benchmark, or accuracy scoring was performed in this audit.

## Independent methodological findings

### 1. The Gaussian metric is exact for its assumed input law, not for the benchmark distribution

For zero-bias ReLU features and (x \sim N(0,I)), the arc-cosine expression in `relu_gram` is the exact second-moment kernel. It is not automatically the expected feature Gram under normalized handwritten-digit inputs. The uniform-noise comparator and real-image calibration arm acknowledge this distribution gap, but neither turns the isotropic Gaussian metric into a digit-distribution metric.

The next scientifically distinct metric experiment should estimate a regularized input second moment/covariance from a permitted, explicitly declared public calibration population and evaluate whether the induced functional metric improves on Gaussian, random, magnitude, and data-free distillation baselines. If any target examples are used, label that arm as calibration/adaptation and keep it out of the strict weight-only/H1 track. A source-only covariance estimate is the cleanest weight-only-compatible variant, but it may not approximate the target input distribution; that limitation must be tested, not assumed away.

### 2. The CNN unrolling changes the parameter-sharing problem

The specified CNN has 1,024 original trainable scalars. Its exact dense unrolling has 384 hidden units and 28,426 stored scalars (6,754 nonzero), as reported. A 32-unit dense selected model has 2,378 stored scalars, which is smaller than the unrolled representation but larger than the original CNN. It is therefore not a compression of the original CNN in parameter count. The selection operation also breaks convolutional weight sharing. Any future CNN compression comparison must count serialized parameters against the original architecture and include a structure-preserving filter/channel-pruning baseline at matched deployment cost.

### 3. The experiment is not strict H1

The teacher networks were trained on the benchmark labels. The method selects units from a trained teacher and refits a readout. This is teacher-dependent compression / weight-only functional approximation. It is neither heterogeneous checkpoint-population synthesis nor target-task zero-update generation. It cannot support H1 or H2. It is also not distillation in the usual student-on-teacher-targets sense unless teacher outputs are used as fitting targets; the current analytic arm uses a kernel-induced readout refit.

### 4. Timing is not end-to-end

The README notes that the analytic Gram construction is outside the fit timer. The current reported fit time therefore excludes an important cost of the method. Any lifecycle comparison must separately report kernel construction, subset selection, readout solve, serialization, cold load and inference. Do not advertise an end-to-end speedup from the current timing column.

## Frozen result interpretation retained

The README's reported width-32 means across four split seeds are:

| Architecture | Teacher balanced accuracy | Analytic balanced accuracy | Analytic query logit NMSE | Decision |
|---|---:|---:|---:|---|
| MLP | 96.77% | 96.30% | 0.017791 | Meets the reported accuracy-retention gate for this architecture |
| CNN | 95.97% | 84.01% | 0.236165 | Fails the reported accuracy-retention gate |

The reported analytic query-logit NMSE is lower than magnitude-refit and uniform-noise in both architectures (.017791 vs .069216/.027321 for MLP; .236165 vs .635523/.256794 for CNN). These are values copied from the branch README, not recomputed in this audit. The overall frozen gate requires both architectures to pass; it did not.

## Blockers

1. Companion archive `ORIGIN_Circuit_45_46.zip` is not in the branch tree or available in this execution. Needed to verify raw rows, per-seed summaries, hashes, split manifests and cold-replay exports.
2. No local clone/working tree was exposed by the GitHub connector, so the repository's exact unittest command and full `run.py` could not be executed directly.
3. No fresh second public benchmark dataset was locally available without downloads; this audit intentionally did not fetch or synthesize a replacement dataset.
4. The current report has only four split seeds on one dataset and two small architectures; these are not independent dataset replications.

## Next discriminating action

Recover the companion ZIP and verify its SHA-256 manifest, all four per-seed CSVs, checks JSON, exports and replay probes against the frozen code. If that evidence is intact, then run a separately frozen distribution-aware metric study on a second public dataset with:
- a source-only covariance metric as the primary weight-only-compatible candidate;
- isotropic Gaussian arc-cosine kernel, random selection, magnitude pruning, and matched-width data-free distillation baselines;
- a real-public-calibration arm explicitly labeled as adaptation/privileged;
- architecture-preserving CNN filter pruning, reporting parameters against the original CNN;
- held-out evaluation data and labels used only once after all selection choices are frozen;
- end-to-end time and serialized parameter counts;
- a gate requiring improvement over the strongest data-free baseline in both architectures without failing a predeclared accuracy-retention threshold.

Do not rerun the same isotropic Gaussian selection on the same digits splits. Do not call this H1. Strict H1 remains a separate, blocked checkpoint-population question requiring a provenance-verified lineage corpus and zero-target-information generation.

## Reproduction status

- Independent micro-checks: 3/3 passed.
- Full 45–46 benchmark reproduction: NOT RUN / BLOCKED by missing companion archive and lack of local repository execution.
- New benchmark scores: none.
- H1/H2 evidence: none.
- Paid compute or external spending: none.
