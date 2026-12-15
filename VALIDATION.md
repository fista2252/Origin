# Archive validation

Packaging validation on CPU, Python environment with PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0.

- 7 isolated test suites, 41 tests passed (9 + 10 + 4 + 6 + 4 + 4 + 4).
- 145 retained original code and numerical data entries matched the source archive bytes.
- 63 JSON files parsed; 32 Python sources compiled.
- Automated text scan found no matches for common credential patterns, personal email patterns, absolute private paths or known device identifiers. This is a limited heuristic check, not a formal secret audit.
- Raw experiment logs and generated checkpoints are not distributed here. Full scientific experiments were not rerun in this packaging pass.

Run `python run_tests.py` to repeat the software checks.
