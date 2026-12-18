# Handoff branch-coverage audit

Date: 2026-12-16. This is a repository metadata/documentation audit, not a model experiment.

## Question
Does the pinned handoff at `research/codex-handoff-45-46` enumerate the research branches that now contain material evidence relevant to ORIGIN?

## Method
- Enumerated the public repository's branches through the GitHub branches API (18 research branches plus main at audit time).
- Read `CODEX_HANDOFF.md` at `research/codex-handoff-45-46`.
- Cross-checked the H1 readiness handoff, the CIFAR-10 lineage readiness audit, main's original hypotheses, journey and V1 checklist, and the active-task specification README.
- Compared branch names and head SHAs, without assuming sibling branches are ancestors of one another.

## Findings
The requested pinned handoff is a dated snapshot from 15 December 2026. It lists the foundational branches through `research/cross-architecture-43-44`, but omits later research-only branches that carry material decision context:
- `research/codex-handoff-45-46` (45–46 weight-only functional approximation pilot)
- `research/h1-pilot27-audit` and `research/h1-paired-delta-audit` (H1 negative-result audits)
- `research/h1-prior-art-modelzoo-audit` (prior-art boundary)
- `research/h1-public-lineage-readiness` (public checkpoint blocker)
- `research/cifar10-sample-readiness-audit` (sample provenance/lineage not verified)
- `research/weight-covariance-pilot` (functional-metric pilot; failed generalization gate)
- `research/active-spec-repro-audit` (structural reproduction audit; active task specification is not strict H1)
- `research/handoff-ledger-refresh` (later evidence-ledger refresh)

The latest handoff itself is not authoritative evidence that these branches are merged or descendants. They are independent refs and must be inspected at their own pinned heads.

## Scientific implications
1. H1 remains unsupported, not disproven. The tested heterogeneous synthetic mixture condition lost to homogeneous in its matched pilot; this is evidence against that implementation/population, not all heterogeneous synthesis.
2. The CIFAR-10 sample is only a smoke-test candidate until its archive is downloaded, checksum verified, and independent training-run IDs are recovered. Epoch snapshots must be grouped by lineage.
3. The 45–48 line of work concerns function approximation/compression and/or audits; it must not be relabeled as strict target-task weight-only synthesis.
4. Active task specification uses target feedback and is a separate, weaker information regime.
5. Public model-zoo / weight-space literature substantially overlaps the broad heterogeneous-weight premise. ORIGIN needs a narrower, testable differentiator and stronger leakage controls.

## Next discriminating action
Resolve the concrete archive blocker for Zenodo record 13144018: retrieve the 44.8 MB public CIFAR-10 sample in an environment with ordinary public download access, verify the published MD5, inspect ZIP member names and safe metadata without executing pickle payloads, and determine independent training lineages. Do not score H1 unless the minimum frozen lineage counts are met. If the archive cannot be fetched, publish the exact HTTP/tool blocker and continue with a reproducibility audit; do not substitute epoch snapshots as independent models.

## Limits
No archive was downloaded in this audit. No training, inference, or new accuracy measurements were performed. This commit only reconciles repository evidence references and research decisions. No external spending or main-branch write occurred.
