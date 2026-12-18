# Independent review — do not merge automatically

This branch adds the reduced-width CPU pilot in a separate experiment directory. It does not replace experiment 10 or establish V1. Base main commit: 6a5cb7d60c7142c099a1cedc4b66fbe724558ca9.

## Verification and transfer inventory

Locally rechecked on 15 December 2026: four unit tests passed, all five frozen hashes matched, and all three exported models replayed successfully (max differences 7.00600484321301e-7, 4.996433158321878e-7, 1.1325327337607938e-6). The source, protocol and 384 privileged diagnostic rows were transferred with matching Git blob hashes. The original report is preserved with a review banner.

Original complete local bundle: ORIGIN_Solver_Independent_Pilot.zip
SHA-256: 2ded8826e32a8eb268b906b978e66c955b6707aa3f303e7a7dac2f9d48b67a8a

The branch is not the complete bundle. The connected file reader exposes only the first 1,000 primary CSV rows, and the GitHub connector cannot directly transfer the local binary exports. Therefore the original 1,728-row results.csv and six files in exports/ remain in the ZIP supplied in the research conversation. The full group summary, source scores, paired decision statistics, export hashes and privileged diagnostic are included here. Full per-episode verification requires the ZIP or a fresh independent rerun. Do not overwrite historical artifacts when rerunning. The replay command requires the original binary files or regenerated exports and their corresponding manifest.

Original results.csv SHA-256: db343dc2d2ffa91fde335c94bbb94ab73bd65f2a859008d6852cc1e771837f21

## Review questions

- Verify the actual source and protocol hashes in FREEZE.sha256 and reproduce in a clean environment.
- Check source relevance, supplied target grammar, dependence of nested support budgets and the privileged versus deployable distinction.
- Check whether the absence of a target-trained MLP baseline, independent task domains and full-scale donors prevents general claims.
- Confirm all failures and construction-time overhead; do not infer lifecycle savings from head fit timings.
- Audit the model-selection and validation design, and decide whether to merge, request changes or retain this as an exploratory branch.

No V1 gate, main-branch evidence record, existing experiment, or website is updated. Do not load untrusted TorchScript or pickle caches. Regenerate source banks locally or use the trusted original bundle.
