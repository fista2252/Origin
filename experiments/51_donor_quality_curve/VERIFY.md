# VERIFY - exp 51 (adversarial check, 18 Dec 2026)

Verdict: **CONFIRMED with caveats**. Status PASS stands.

## Checks
- **Pre-registration:** PROTOCOL.md mtime 12:35:07. run.py 12:35:38, analyze.py 12:36:00, first results 12:47:49. The gates (G1, G1b, G2, G3, the c* rule and the status rule) in PROTOCOL.md match analyze.py and the claim exactly. The folder is untracked in git, so there is no commit history. Mtimes are the only ordering evidence.
- **Independent recompute:** a separate script (stdlib csv + numpy, not analyze.py) read results_seed*.csv and probe_seed*.json. Every number in the claim's key_numbers reproduces, to the 3rd decimal. That covers c* = T80 in all seeds, with probe 0.069/0.044/0.062; compiler 0.134/0.109/0.156; support_mlp 0.760/0.791/0.713; raw_rbf 0.559/0.611/0.593; D_mlp +0.641/+0.695/+0.548; D_rbf +0.421/+0.519/+0.415; exact group 48/47/43; T0, T10, T160, T640 and noise rows; and n=32 at c*. G2 has 15/15 conditions, all with D_mlp > 0. G3 passes in 3/3 seeds. Each (seed, condition, n) has 48 unique episodes, with no duplicates and no NaN.
- **Reduced rerun:** seed 0, T80 bank retrained from scratch (about 20 s), then the compiler and raw_rbf on all 48 n=64 episodes. Probe median 0.069401. Compiler median 0.13368, raw_rbf median 0.55880. The maximum absolute per-episode difference from the CSV is 0.0 for both. This is a bit-exact reproduction. support_mlp was not rerun.
- **Leakage:** none found. c* is chosen from source probe NMSE only, against clean truth on fresh probe inputs. solve, kernel_fit and the support MLP see only x[:n], y[:n]. Query points 64: are used only for scoring. Targets are identical across conditions within a seed, so the comparison is paired.
- **Seed as unit:** yes. The gates are per-seed medians over 48 episodes, and all 3 seeds must pass.
- **Baselines:** raw_rbf tunes length scale and ridge by LOO on the support, which is fair. support_mlp uses fixed exp 09 hyperparameters (240 steps, wd 0.01, width 320), untuned, and the same init seed 8803 for all seeds. It is weak (median NMSE 0.71-0.79), as the README admits. G1b vs raw_rbf is the meaningful gate.

## Caveats the claim should keep
1. The structural advantage is built in. Targets are exactly affine + pairwise + triple products of the donor-mechanism outputs, which is the compiler's search space. Donors are imperfect only in approximation error. The test therefore shows tolerance to noisy features of the correct mechanism. It does not show that composition works when the mechanisms differ. The README states this.
2. Where donor quality is truly poor, the advantage disappears. At T10 (probe NMSE about 0.30-0.32) the compiler vs raw_rbf difference is +0.006/-0.056/-0.035, which is a tie or a loss. At T0 it loses clearly. The phrase "Holds up with imperfect donors" applies only for probe NMSE <= about 0.2.
3. "Target NMSE about 1.6-2.5x the probe NMSE" is approximate. The seed 2 T80 ratio is 2.53, and T0 is excluded.
4. Support-labelled composition, not strict H1. One synthetic grammar, 3 seeds.
