# VERIFY — exp 53 (adversarial check, 19 Dec 2026)

Verdict: CONFIRMED_WITH_CAVEATS. Gate PASS reproduced.

## Checks
- Protocol before results (mtime only; folder untracked in git): PROTOCOL.md 18 Dec 18:04:51, run.py 18:07:05, first results CSV 18:12:56, analysis.json 18:29:44. Protocol was not edited after the results.
- Gate text: README states the same rule (50 cells, median paired diff > 0 over 48 pair+triple episodes) and does not change it.
- Raw files: 5 x 2,016 rows, no duplicate keys, no non-finite NMSE, 48 main / 16 link / 16 x 5 off-grammar episodes per bank per n.
- Independent recompute (new script, pairing by episode key): 50/50 cells positive, minimum 0.0515. Every key number in the claim matches to 3 d.p.: main 0.007 vs lasso 0.140 (n32), 0.006 vs 0.068 (n64); link, ratio, compose, max3, sin_sum, unrelated medians and banks-won all match. The bank-0 check against exp 47 is 4.2e-8.
- Reduced rerun: bank 3, n=32, 12 main + 6 off-grammar (max3, unrelated) episodes; trained_compiler, lasso_poly2 and ridge_hidden. Max abs NMSE diff vs CSV = 0 (exact).
- Leakage: every fit uses support rows [:n] only. Standardisation uses support stats. Query rows [64:] are used only for prediction and NMSE. Ridge LOO and LassoCV/ENetCV CV are on support only. None found.
- Seed/unit: the bank is the unit (n=5). The gate is per bank, with no pooled p-values.

## Caveats / issues
1. The headline "10-100x" overstates the gap to the *best* dense model: 0.140/0.007 = 20x (n32) and 0.068/0.006 = 11x (n64). ~100x holds only against ridge_lin and ridge_hidden.
2. Built-in advantage: in-grammar targets come from the same grammar the compiler searches. The dense baselines get no such prior. The gate shows that grammar-matched sparse selection beats generic dense fits; it does not show a general superiority.
3. Off-grammar margins are small or mixed. On ratio at n64, 0.148 vs 0.162. On sin_sum, "ties" is generous: at n64 lasso wins 4/5 banks and ridge_lin 3/5. All of this is descriptive (16 episodes per family per bank).
4. The protocol says ridge_hidden uses a "dual/kernel form". The code uses thin SVD of the 32x2688 matrix. This is mathematically equivalent, so it is not a real deviation.
5. Provenance rests on filesystem mtimes only; nothing is committed.

Files: VERIFY.md (this). The rerun script is in the session scratchpad, not this folder.
