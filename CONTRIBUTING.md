# Contributing to ORIGIN

ORIGIN is an independent research project investigating cheaper construction of neural models through computational reuse, weight generation and fitted solvers. Researchers, students and software engineers are welcome. A failed experiment with a strong control is valuable.

## Start here

1. Read the [research journey](docs/JOURNEY.md), [current results](README.md), and [V1 readiness gates](docs/V1_CHECKLIST.md).
2. Browse [good first issues](https://github.com/fista2252/Origin/labels/good%20first%20issue) and [open issues](https://github.com/fista2252/Origin/issues). Comment before undertaking a large change to avoid duplicating work.
3. Fork the repository and work on a branch. Keep each pull request focused.
4. Use the [reproduction guide](docs/REPRODUCE.md) and relevant experiment README. For historical tests, install compatible dependencies from `requirements.txt` and run `python run_tests.py` at the repository root. Run focused tests for newer code using its local instructions. Record your environment.
5. Submit a pull request with a concise explanation, commands, test results, and limitations.

## Useful contributions

- Reproduce existing results on different hardware; report discrepancies rather than hiding them.
- Add a stronger baseline, leakage control, or trained-versus-random donor comparison.
- Improve CPU setup, portable inference exports, tests, or reproducibility documentation.
- Propose new task families with independently trained donors and realistic support budgets.
- Measure end-to-end lifecycle cost at matched performance, including failed trials.

## Research standards

For a new experiment, define the hypothesis, acceptance criterion, split, seeds, source overlap rules, data permissions, controls, and compute budget before scoring. Keep development and final evaluation separate. Distinguish zero-example remapping, unseen-concept transfer, and few-shot adaptation. Match target examples and search budgets. Report per-task results, not only selected successes, and compare to strong simple methods. Use independent tasks or donor populations for statistical claims.

Place new experiments in a clearly named directory with a README, runnable code, dependency instructions, protocol, tests where applicable, raw metrics or a compact reproducible result manifest, and explicit limitations. Do not overwrite historical measurements. Avoid claims of a universal model generator or a speedup without matched evidence.

Do not commit private agent instructions, personal data, secrets, local machine paths, large regenerated checkpoints, or logs that reveal sensitive details. Document third-party sources and their licenses. By contributing original code or documentation, you agree to license your contribution under the [MIT License](LICENSE); see [licensing scope](LICENSING.md) for other artifacts.

Be respectful and specific in technical discussions. Evidence matters more than agreement.
