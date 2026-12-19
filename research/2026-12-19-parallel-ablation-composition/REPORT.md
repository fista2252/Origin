# ORIGIN parallel ablation and composition test — 2026-12-19

Completed 60 cases, 360 method rows, 20 worker processes, in 8.74s. Each method used 192 target training observations, 64 in-domain test observations and 2,048 extrapolation points. GREEN requires both NMSE <= 0.01.

| Family | Method | Median test | Worst test | Median extrap | Worst extrap | GREEN / 10 |
|---|---|---:|---:|---:|---:|---:|
| softplus | composed_mul_32 | 0.0002977 | 0.01124 | 0.02162 | 0.3316 | 3 |
| softplus | full_dictionary | 1.297e-9 | 3.262e-9 | 3.685e-5 | 7.07e-5 | 10 |
| softplus | mlp_reference | 0.007989 | 0.02539 | 0.0231 | 0.09294 | 1 |
| softplus | random_16 | 0.0001742 | 0.01493 | 0.01501 | 1.293 | 3 |
| softplus | source_selected_16 | 0.05233 | 0.1395 | 0.2907 | 6.427 | 3 |
| softplus | target_selected_16 | 0.002989 | 0.009224 | 0.07111 | 0.2769 | 1 |
| erf | composed_mul_32 | 0.008793 | 0.03426 | 0.3863 | 2.362 | 0 |
| erf | full_dictionary | 4.344e-8 | 1.569e-6 | 0.0003262 | 0.08757 | 7 |
| erf | mlp_reference | 0.006428 | 0.06226 | 0.0539 | 0.1266 | 0 |
| erf | random_16 | 0.001338 | 0.01997 | 0.06563 | 0.6924 | 2 |
| erf | source_selected_16 | 0.0005049 | 0.002903 | 0.01625 | 0.2126 | 1 |
| erf | target_selected_16 | 0.000875 | 0.004889 | 0.01785 | 0.798 | 3 |
| sinc | composed_mul_32 | 1.723e-6 | 3.799e-5 | 0.002347 | 0.02406 | 8 |
| sinc | full_dictionary | 1.701e-7 | 9.633e-6 | 0.002815 | 0.08992 | 6 |
| sinc | mlp_reference | 0.008827 | 1.604 | 0.3315 | 2.252 | 0 |
| sinc | random_16 | 0.004715 | 0.04232 | 0.6061 | 4.4 | 0 |
| sinc | source_selected_16 | 0.07277 | 0.7381 | 2.986 | 23.31 | 0 |
| sinc | target_selected_16 | 0.0002244 | 0.001493 | 0.02914 | 1.605 | 0 |
| atan | composed_mul_32 | 0.0006597 | 0.02861 | 0.02507 | 2.746 | 3 |
| atan | full_dictionary | 1.531e-6 | 1.242e-5 | 0.003233 | 0.07285 | 7 |
| atan | mlp_reference | 0.008504 | 0.04053 | 0.06923 | 0.1266 | 0 |
| atan | random_16 | 0.0007356 | 0.03387 | 0.05129 | 1.651 | 1 |
| atan | source_selected_16 | 0.0002423 | 0.008251 | 0.04623 | 0.4041 | 2 |
| atan | target_selected_16 | 5.793e-5 | 0.0003652 | 0.02091 | 0.04097 | 4 |
| logsumexp | composed_mul_32 | 0.001338 | 0.01896 | 0.0687 | 0.4799 | 1 |
| logsumexp | full_dictionary | 9.888e-10 | 2.665e-8 | 4.181e-5 | 5.662e-5 | 10 |
| logsumexp | mlp_reference | 0.006081 | 0.0569 | 0.02053 | 0.07853 | 0 |
| logsumexp | random_16 | 0.0002909 | 0.01859 | 0.02024 | 0.7476 | 5 |
| logsumexp | source_selected_16 | 0.002602 | 0.06683 | 0.05331 | 0.675 | 0 |
| logsumexp | target_selected_16 | 0.005333 | 0.01088 | 0.0249 | 0.2079 | 2 |
| smooth_abs | composed_mul_32 | 0.005312 | 0.04694 | 0.222 | 1.164 | 0 |
| smooth_abs | full_dictionary | 4.433e-6 | 2.207e-5 | 0.1093 | 0.2156 | 2 |
| smooth_abs | mlp_reference | 0.007383 | 0.0594 | 0.04495 | 0.1655 | 0 |
| smooth_abs | random_16 | 0.0007235 | 0.01434 | 0.06443 | 0.5278 | 1 |
| smooth_abs | source_selected_16 | 0.002161 | 0.007974 | 0.08155 | 0.3505 | 0 |
| smooth_abs | target_selected_16 | 0.002781 | 0.02071 | 0.06382 | 0.7495 | 0 |

## Interpretation and limitations

The source-selected, random, target-selected, full dictionary and composed-product arms are controlled ablations. The composed-product arm uses an explicitly hand-coded multiplication operator and target-label feature selection; it is not autonomous primitive discovery. The source-selected arm has 480 extra source observations and therefore is not equal-total-query-budget with target-only arms. Synthetic analytic tasks only; no FLOP or peak-memory accounting; MLP is a modest reference. These results do not establish general weight synthesis or strict H1.

## Immediate readout

The full dictionary was strongest overall, but its feature bank is hand-designed. Cross-family selected atoms remain unreliable; random 16 sometimes beat source-selected 16, suggesting the transfer score may not identify reusable atoms. The composition arm is promising on sinc (8/10 GREEN) but poor elsewhere. Because the composition arm used target-label correlation and a large product-feature pool, this is evidence of useful engineered feature interactions, not discovered reusable primitives.

Next: equalize total query budgets, add random-product and source-selected-product controls, evaluate unseen families and hide family identity from the evaluator.
