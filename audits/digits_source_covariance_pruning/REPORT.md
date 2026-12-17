# Result — source-distribution covariance functional pruning on digits
Executed in Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, scikit-learn 1.8.0; one Torch thread. 1,347 train / 450 test. Five teachers, 180 updates each; mean teacher accuracy 0.972889.

| Width | Metric | Isotropic Gaussian | Source empirical all | Source empirical 128 |
|---:|---|---:|---:|---:|
| 24 | Accuracy | 0.953778 | 0.957333 | 0.952444 |
| 24 | Teacher-logit NMSE | 0.072250 | **0.036483** | 0.054924 |
| 48 | Accuracy | 0.965333 | 0.972889 | 0.966667 |
| 48 | Teacher-logit NMSE | 0.019395 | **0.008841** | 0.017324 |

All-training-input empirical Gram reduced mean NMSE by 49.5% at width 24 and 54.4% at width 48 versus isotropic Gaussian; it won NMSE on all five seeds at both widths. The 128-row source subset also improved mean NMSE, but less strongly.

Interpretation: narrow evidence that source input-distribution covariance improves this functional pruning metric on digits. Empirical methods use unlabeled source training inputs. This is pruning/readout reconstruction of already trained target-task teachers, not complete generated-network synthesis, H1 or H2. One small dataset, one split, one architecture, five initializations; no significance or broad generalization claim. Next test: second architecture and independent split, matched source-input budget, random/magnitude controls. H1 remains unsupported.
