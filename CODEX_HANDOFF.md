# ORIGIN Codex handoff addendum

**17 December 2026 — paired-control RNG design audit.** Historical handoff: [research/codex-handoff-45-46/CODEX_HANDOFF.md](https://github.com/fista2252/Origin/blob/research/codex-handoff-45-46/CODEX_HANDOFF.md). Main remains the immutable base.

## New ledger entry
- `research/five-bank-paired-control-design-audit`: source-level audit confirms the five-bank preflight reserved distinct bank-level truth/input/init/minibatch seed namespaces, but did not specify within-bank paired exposure for relevant vs unrelated controls or independent confirmatory task/support/query namespaces.
- Existing Experiment 09 pairs source inputs and minibatch indices across relevant/unrelated populations; its initial random control is an unchanged initialization subset, not a per-donor matched-initialization pair.
- Added a proposed seed namespace guardrail and explicit analysis unit. This is protocol design, not numerical model evidence.

## Current decision
Five-bank preflight remains a successful data/seed distinctness preflight only. Do not call it a trained replication. Before training, freeze bank-independent truth/input/init/minibatch/task/support/query streams, within-bank paired source-input and minibatch exposure, and fresh target query draws. Treat each bank as the inferential unit. Experiment 09 remains support-labelled composition/adaptation, not strict H1.

## Next discriminating experiment
Run the five-bank confirmatory donor/compiler comparison with the completed manifest and existing baselines, preserving within-bank pairing and reporting five bank-level contrasts. Strict H1 remains a separate zero-target-information track with homogeneous/heterogeneous populations, retrieval, aligned interpolation and PCA/statistical controls.
