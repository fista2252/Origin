# 51 - Donor quality curve for the exp 09 donor compiler (frozen protocol)

Frozen 18 Dec 2026, before any donor bank in this folder is trained and before any target episode is scored.
The only measurement taken before freezing was the wall time of 20 random-data AdamW steps (0.135 s/step on 1 CPU thread), used to size the run.

## Question

Exp 09 donors were near-perfect (relevant-donor probe NMSE median 0.0029). Real model zoos will not contain near-perfect
models of the exact source mechanisms. Does the donor compiler's advantage over support-only baselines survive donors
whose probe NMSE is one to two orders of magnitude worse (under-trained donors), and donors trained on noisy labels?

## Relation to the registry (what is new)

Exp 09, 11, 12 and 47 all use donors trained for exactly 640 AdamW steps on clean labels (probe NMSE ~0.003).
No registry entry varies donor quality. Exp 47 (five-bank replication) varies bank seeds, not donor quality; this experiment
uses its own independent truth/input/init/task seeds but does not attempt to be the five-bank replication.
Track: support-labelled composition (the compiler sees 32/64 target labels). This is **not** strict H1.

## Design

Code reuse: `truths`, `uniform`, `ParallelMLP` from `09_donor_compiler/source.py`; `solve`, `candidates`, `predict` from
`09_donor_compiler/compiler.py`; `kernel_fit`, `ordinary_models` (support-only MLP, width 320, 240 full-batch AdamW steps)
from `09_donor_compiler/benchmark.py`. All imported unchanged. Only the relevant 12-donor bank is trained (no unrelated bank).
Donor architecture unchanged: 8->224->224->224->1 tanh-GELU. Device: CPU, 1 thread.

Seeds. Three independent seeds s = 0, 1, 2. Each seed has its own truth seed (`51000+s`), source-input seed (`51100+s`),
torch initialisation seed (`51200+s`), minibatch seed (`51300+s`), label-noise seed (`51400+s`), group-split seed base
(`51500+s`), task seed pair (`51600+s`, `51700+s`). The seed (one independent synthetic world + donor init + target draw)
is the statistical unit.

Donor conditions per seed (all from the same initial weights, same minibatch index sequence, 24,576 source inputs, batch 256,
AdamW lr 0.002, wd 1e-4, lr x0.4 at round(0.625 T) and round(0.875 T), the exp 09 schedule scaled to T):

- clean budgets T in {0, 10, 20, 40, 80, 160, 320, 640}. T = 0 is the untrained initialisation (exp 09's random arm).
- label-noise donors at T = 640: standardized source labels plus fixed iid Gaussian noise with sd sigma in {0.3, 1.0, 3.0}
  (one noise draw per seed; noise variance sigma^2 relative to unit label variance).

Donor quality = NMSE of each donor on 4,096 fresh probe inputs against the **clean** standardized truth; condition quality
= median over the 12 donors.

Targets: exp 09 pair and triple families (main, in-grammar), same generator formulas and common-mode offset as exp 09
`benchmark.episodes`, 12 pair + 12 triple test groups after 4 reserved groups, 2 task seeds each = 48 episodes per seed,
64 support + 1,024 query inputs. Targets are generated from the clean truths and are identical across donor conditions
within a seed (paired). Supports n in {32, 64} (32 = first 32 points). Link family not scored (out of scope).

Methods scored per (seed, condition, episode, n):
- `compiler`: exp 09 compiler (support-only exhaustive 1-3 donor multilinear search, LOO with complexity penalty) on the condition's bank.
- `donor_rbf`: exp 09 RBF ridge on the condition's donor responses (secondary).
- Donor-free, condition-independent: `support_mlp` (exp 09 support-only GELU MLP), `raw_rbf` (exp 09 RBF ridge on x).
- `exact_compiler`: compiler on exact source values (privileged upper reference).

Recorded: query NMSE, selected donor ids, exact group match.

## Pre-registered gates

Let D_s(c, n, B) = median over the 48 main episodes of [NMSE(B) - NMSE(compiler with condition c)], seed s.

The "~0.05 condition" c*_s is chosen per seed from **source probe data only** (no target data): the clean budget T > 0
whose median donor probe NMSE is closest to 0.05 in absolute log ratio.

- **G1 (primary, assigned gate):** D_s(c*_s, 64, support_mlp) > 0 **and** median compiler NMSE < median support_mlp NMSE,
  in all 3 seeds.
- **G1b (stronger baseline):** D_s(c*_s, 64, raw_rbf) > 0 in all 3 seeds. raw_rbf was the strongest donor-free baseline in exp 09.
- **G2 (robustness band):** for every clean condition with median probe NMSE <= 0.2, D_s(c, 64, support_mlp) > 0, all 3 seeds.
- **G3 (noise):** for sigma = 1.0 noisy donors, D_s(c, 64, support_mlp) > 0 and D_s(c, 64, raw_rbf) > 0, all 3 seeds.

Overall status: **PASS** if G1 and G1b pass; **PARTIAL** if G1 passes and G1b fails; **FAIL** if G1 fails.
G2 and G3 are reported as separate pre-registered results and do not change the overall status.
If c*_s has median probe NMSE outside [0.02, 0.125] in any seed, that is reported as a caveat (the budget grid missed ~0.05).

Descriptive (no gate): per-seed curves of compiler median NMSE, fraction of episodes < 0.05 NMSE, exact-group recovery
(out of 48) versus donor probe NMSE, at n = 32 and 64; same for donor_rbf; the same contrasts at n = 32.

## Claim boundary

A pass shows that, within exp 09's synthetic 8-D composition grammar, the compiler's support-labelled advantage survives
donors of the stated probe NMSE. It says nothing about real checkpoints, other architectures, mismatched source mechanisms
(donors that approximate a *different* function than the one composed), or strict zero-label H1.
