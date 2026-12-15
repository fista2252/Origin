# ORIGIN experimental bundle
Read RESEARCH_REPORT.md and PROTOCOL.md. See `../../docs/ORIGINAL_HYPOTHESES.md`. This is a completed synthetic pilot plus an incomplete longer-duration sensitivity run. No paid services used.

Python 3.11–3.13 with compatible dependencies. Tested on Python 3.13.5 / torch 2.10.0+cpu / numpy 2.3.5 / scipy 1.17.0. On Windows PowerShell, from the extracted folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch numpy scipy
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe origin.py --device cpu --out rerun_flat --threads 2
.\.venv\Scripts\python.exe set_origin.py --device cpu --zoo rerun_flat --out rerun_graph --threads 2
.\.venv\Scripts\python.exe dictionary_ablation.py --device cpu --seed 101 --zoo rerun_flat --out rerun_dictionary
.\.venv\Scripts\python.exe dictionary_ablation.py --device cpu --seed 202 --zoo rerun_flat --out rerun_dictionary
```

Linux/macOS: substitute `python` in an activated venv. CPU suffices; no CUDA required. For GPU, install a compatible PyTorch CUDA wheel from pytorch.org, use `--device cuda`, and keep FP32. Runs across software/hardware versions may differ numerically. Use a fresh output directory for each run. `--resume` in set_origin.py is for an interrupted run with identical zoo, steps, seeds, and configuration; it skips complete 50-row checkpoint groups but does not validate the original config. Do not resume with changed settings. Longer flat sensitivity results are incomplete, not a separate completed result.

Artifacts: results/ = original flat checkpoint zoo, manifests, metrics, novelty diagnostics, summaries and generator state dicts; set_results/ = graph results and checkpoints; dictionary_results/ = isolated dictionary ablation results and checkpoints; sensitivity/ = partial run; *.log = execution and test logs. No actual LLM, voice or image weights were used. Checkpoints are PyTorch state dictionaries produced by this experiment; use `torch.load(..., weights_only=True)` if inspecting. 


**Archive note:** Any mentioned generated checkpoints, binary arrays or execution logs are outputs of the historical scripts and are not included. Regenerate as necessary using the source code.
