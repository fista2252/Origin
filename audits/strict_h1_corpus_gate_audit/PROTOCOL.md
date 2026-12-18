# Strict H1 corpus gate: independent validator audit

Date: 2026-12-16. This is a bounded software/provenance audit, not a model-performance experiment.

## Frozen scope and acceptance criteria

Before running tests, the audit scope was frozen to the existing public CIFAR sample manifest and validator. The validator must fail closed unless all five provenance booleans are true, at least five unique source lineage IDs and three unique target lineage IDs are present, source and target IDs are disjoint, the archive name is a safe basename, and the published MD5 is well-formed. If archive bytes are supplied, the validator must require the file to exist and stream its digest in bounded 1 MiB blocks. No checkpoint deserialization or remote code execution is permitted.

Fixed test cases: (1) valid metadata, (2) each missing provenance gate, (3) repeated epoch snapshots masquerading as five lineages, (4) source/target overlap, (5) path traversal filename, (6) matching and mismatching archive bytes. This audit makes no model-quality claim.

## Findings in predecessor validator

The prior validator only required `lineage_ids_available=true` and the substring `verified` in a free-text license field. It did not enforce five/three lineage counts, source-target disjointness, architecture schema verification, split verification, or actual checksum verification as prerequisites for eligibility. Missing local archives generated warnings rather than blocking H1 eligibility. Its `read_bytes()` checksum path loads the whole archive into memory, and the manifest filename was joined without basename/path containment validation.

These are gate-enforcement defects, not evidence that the CIFAR model population is unusable.

## Corrected implementation

`strict_h1_gate.py` uses explicit booleans and lineage IDs, rejects overlap and unsafe filenames, requires archive presence when a directory is supplied, and computes MD5 incrementally in 1 MiB blocks. It is metadata-only and never opens model checkpoints.

## Results

Six standard-library unit tests passed on CPU (Python unittest; 0.017 s in the isolated test execution). They cover the six frozen cases above. This does not verify the actual CIFAR archive; its bytes remain unavailable and the published MD5 remains unverified.

## Decision

The sample remains NOT H1-eligible. The previous candidate manifest still lacks verified license, schema, lineage map, source-target split and downloaded checksum. Do not promote it based on this validator alone. Next action remains retrieving the 44.8 MB public archive, verifying MD5 before safe metadata inspection, and establishing enough independent lineages. If the archive cannot establish five source plus three held-out target lineages, reject it as a confirmatory H1 corpus and identify a different openly licensed small checkpoint zoo.

## Reproduction

From this directory:
```sh
python -m unittest -v test_strict_h1_gate.py
```
