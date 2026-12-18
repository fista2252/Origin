# Frozen protocol — Model Zoo initialization-lineage proof audit

Date: 2026-12-17

## Question
Does the previously reported 6/6 same-seed MNIST/Fashion-MNIST hash equality constitute an independently instantiated cross-dataset comparison?

## Frozen review procedure
1. Inspect the committed audit implementation and identify all inputs to the hash function.
2. Inspect the upstream MNIST and Fashion-MNIST generator scripts and shared model constructor/seed wrapper.
3. Separate directly observed code facts from conditional deterministic implications and archive-level claims.
4. Do not download or deserialize checkpoints; no performance scoring is permitted.
5. Preserve the original report and publish a correction/limitation rather than rewriting prior evidence.

## Acceptance criteria
- Confirm whether dataset identity/configuration is actually passed into each hash computation.
- Confirm whether the two compared states are produced by separate dataset-specific execution paths.
- Verify the shared seed reset and common constructor facts from upstream source.
- State explicitly what remains unverified at archive level.

## Result interpretation
A repeated call to the same seed-only function verifies deterministic self-consistency, not independent cross-dataset execution. Shared source code and configs can support a conditional deterministic inference, but only archive artifacts or separately executed dataset-specific code paths can establish an archive-level result.
