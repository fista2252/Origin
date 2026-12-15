# ORIGIN research handoff

**Snapshot taken on 15 December 2026.** ORIGIN has runnable research exports and a numerical CSV generator. Its central V1 question is still open. Does automatic source reuse and weight construction preserve conventional quality across genuinely different tasks while reducing total cost by at least 10×?

## Read and run

1. Read the [V1 checklist](V1_CHECKLIST.md) and [dated progress record](PROGRESS.md). They describe the decision criteria and evidence available as of this snapshot.
2. Read the [journey](JOURNEY.md) for changes of direction and earlier dead ends. Use the [model catalog](MODELS.md) to find the artifact for a specific task and the [prior work comparison](PRIOR_ART.md) to find the closest published methods.
3. From the repository root, use `python -m pip install -r requirements.txt`, `python run_tests.py`, and `python -B lab/demo.py`. The last command replays a mixed-wave model selected after scoring. Use the [reproduction guide](REPRODUCE.md) for packaging, transfer, and baseline commands.
4. For the quickest zero-example artifact replay, from `transfer/`, run `python zero/predict.py --model proof/primes/model.npz --input proof/primes/evaluation.npy`. Compare with the [recorded predictions](../transfer/proof/primes/predictions.csv). The 450 images were held out by the source model. The source learned all ten digit identities and the named target is a regrouping.

## Resume the experiments

- Use a new, separately versioned evaluation directory. Lock task and source provenance, independent target queries, source exposure boundaries, metrics and threshold, conventional baselines, controls, seed list, and lifecycle workload before measuring the blind set.
- Treat the automatic assembler as the intervention. Run identical target support through conventional, trained, random, empty-bank, and fixed-feature alternatives. Preserve source-selection and translation traces for every export. Record how many trainable, generated, fixed, and shared weight values actually affect the output.
- Use the historical digit transfer results to design the negative controls. Fixed patch features helped in one fresh-blind follow-up after the trained route dropped out. A high source-task score alone did not predict useful few-shot features.
- Recheck deployable artifacts in a fresh process. Save weights, model card, input/output contract, timing and cost ledger, scores and per-episode predictions, split and code IDs, and SHA-256 hashes. Report cold and amortized costs separately and keep the conventional comparison on the same workload.
- Update the dated record after a run. When any gate fails, write down the smallest next test that could change the scaling decision.

The multi-domain results share data or generated rules in several lanes. The more rigorous follow-ups use independent populations or new queries where available. The [evidence index](PROGRESS.md#evidence-index) links the raw measurements and the conditions behind each result. The public record documents the experiment history and artifact dates without asserting an originality or legal priority conclusion.
