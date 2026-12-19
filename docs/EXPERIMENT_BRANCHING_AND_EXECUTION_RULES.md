# ORIGIN parallel follow-up protocol
For every experiment batch after 2026-12-19:
1. Create a new Git branch before committing; never write to main directly.
2. Use branch name research/<short-topic>-YYYY-MM-DD and base it on the latest relevant research branch (or main if no active research branch).
3. Commit the protocol, executable code, raw per-seed results, query logs where applicable, and report.
4. Keep experiment branches isolated; do not merge into main without explicit review/approval.
5. Run independent arms concurrently where resources permit; record worker count and wall time.
6. Pre-register target families, seeds, budgets, split, metrics, thresholds, and exclusions before running.
7. Include baselines and ablations, equalize information budgets or report differences clearly.
8. Preserve failures and invalid runs; do not silently discard seeds.
9. Distinguish exploratory results from evidence of primitive discovery, weight synthesis, or strict H1.
10. Every report must state limitations and propose a falsifiable next experiment.
