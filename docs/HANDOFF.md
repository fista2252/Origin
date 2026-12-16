# ORIGIN research roadmap

**Snapshot taken on 15 December 2026.** ORIGIN has runnable research exports and a numerical CSV generator. The latest 103k-donor experiment passed all 96 pair and triple trials in one synthetic domain, and only 5/32 saturating-link trials. Six stand-alone exports with 206,086 or 309,131 scalars passed isolated replay. V1 remains open across three genuinely different families and for ≥10× matched lifecycle savings. [103k-donor experiment](../experiments/09_donor_compiler/README.md)

## Read and run

1. Read the [V1 checklist](V1_CHECKLIST.md) and [dated progress record](PROGRESS.md). They describe the decision criteria and evidence available as of this snapshot.
2. Read the [journey](JOURNEY.md) for changes of direction and earlier dead ends. Use the [model catalog](MODELS.md) to find the artifact for a specific task and the [prior work comparison](PRIOR_ART.md) to find the closest published methods.
3. From the repository root, use `python -m pip install -r requirements.txt`, `python run_tests.py`, and `python -B lab/demo.py`. The last command replays a mixed-wave model selected after scoring. Use the [reproduction guide](REPRODUCE.md) for packaging, transfer, and baseline commands.
4. For the quickest zero-example artifact replay, from `transfer/`, run `python zero/predict.py --model proof/primes/model.npz --input proof/primes/evaluation.npy`. Compare with the [recorded predictions](../transfer/proof/primes/predictions.csv). The 450 images were held out by the source model. The source learned all ten digit identities and the named target is a regrouping.
5. From `experiments/09_donor_compiler/`, install `requirements.txt` and run `python replay.py`. This compares six standalone TorchScript models against their original outputs on 6,144 query rows and verifies artifact checksums.

## Resume the experiments

- Use a new, separately versioned evaluation directory. Lock task and source provenance, independent target queries, source exposure boundaries, metrics and threshold, conventional baselines, controls, seed list, and lifecycle workload before measuring the blind set.
- Treat the automatic assembler as the intervention. Run identical target support through conventional, trained, random, empty-bank, and fixed-feature alternatives. Preserve source-selection and translation traces for every export. Record how many trainable, generated, fixed, and shared weight values actually affect the output.
- Use the historical digit transfer results to design the negative controls. Fixed patch features helped in one fresh-blind follow-up after the trained route dropped out. A high source-task score alone did not predict useful few-shot features.
- Start with the current scalar failure. Fit a small saturating-residual head and compare it with the frozen multilinear baseline on new, reserved groups at 32 and 64 labels. Require paired gains on fresh link tasks, preserve pair and triple accuracy, and retain the matched random and exact-source controls. Keep model scale on hold while the breadth, quality, and lifecycle gates remain open.
- Recheck deployable artifacts in a fresh process. Save weights, model card, input/output contract, timing and cost ledger, scores and per-episode predictions, split and code IDs, and SHA-256 hashes. Report cold and amortized costs separately and keep the conventional comparison on the same workload.
- Update the dated record after a run. When any gate fails, write down the smallest next test that could change the scaling decision.

The multi-domain results share data or generated rules in several lanes. The 103k-donor protocol was fixed locally before scoring and committed publicly afterward. Use a public commit before future scoring when an independent timestamp matters. The evidence index links the raw measurements and the conditions behind each result. [Dated evidence](PROGRESS.md#evidence-index)


## 2026-12-16 — CIFAR sample lineage/provenance readiness audit

- Branch: `research/cifar-sample-lineage-provenance-audit`.
- Audit: `audits/cifar_sample_lineage_provenance_audit/README.md`; machine-readable candidate manifest and standard-library validator/tests are alongside it.
- Candidate: Zenodo 13144018 CIFAR-10 CNN sample, published 44.8 MB, MD5 `7d210344db91280ee0943dae089188b0`, filename `cifar10_cnn_sample_ep21-25.zip`. The SANE download script confirms the URL but does not verify the checksum or provide lineage mapping.
- Important split rule: five epoch snapshots are not five independent lineages. Model count, run IDs, seeds, parent relationships, full tensor schema, and exact record-level licensing remain unverified.
- Larger alternatives inspected: CIFAR-10 ResNet-18 archive 164.9 GB; CIFAR-100 ResNet-18 archive 41.7 GB. They exceed this bounded storage budget.
- Download blocker: sample archive bytes could not be retrieved in this execution environment; published MD5 is recorded but not verified. No extraction, model loading, training, or scoring was performed.
- CPU verification: 3/3 manifest validator tests passed; manifest has 0 schema errors and 2 epoch-snapshot warnings.
- Decision: candidate corpus is not H1-eligible. This is a readiness blocker, not a negative H1 result. Do not train or score until checksum, exact license, architecture/tensor schema, and lineage-disjoint split are verified.
- Next action: obtain the 44.8 MB archive in an environment with working Zenodo access; verify MD5; inspect ZIP member names and safe metadata only; map model IDs to run/seed/parent and epochs. If insufficient independent lineages, reject this sample for confirmatory H1 and identify another small licensed zoo.
