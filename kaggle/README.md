# ORIGIN Kaggle Runner

This branch contains the reusable Kaggle execution bootstrap. It is separate from main.

## What it does
1. Reads queue.json from this branch.
2. Clones each registered experiment branch.
3. Runs its declared Python entrypoint.
4. Captures logs, CSV/JSON outputs, and runtime metadata.
5. Pushes one consolidated result bundle to a new results/kaggle-<UTC timestamp> branch.

It never pushes to or merges into main.

## One-time Kaggle notebook setup

The notebook must have a Kaggle Secret named exactly ORIGIN_GH_TOKEN. The GitHub fine-grained token should be limited to repository fista2252/Origin with Contents: Read and write. Never print the secret or put it in notebook source.

Paste this single cell into the notebook and run it:

~~~python
from kaggle_secrets import UserSecretsClient
import os, subprocess

os.environ["ORIGIN_GH_TOKEN"] = UserSecretsClient().get_secret("ORIGIN_GH_TOKEN")
subprocess.run([
    "git", "clone", "--depth", "1", "--branch", "infra/kaggle-runner",
    "https://github.com/fista2252/Origin.git",
    "/kaggle/working/origin-runner"
], check=True)
%run /kaggle/working/origin-runner/kaggle/runner.py
~~~

If the notebook already contains a clone at that path, remove that folder or use a fresh Kaggle session before rerunning the bootstrap cell.

## Initial queue
- SFS-005–012: 64 seeded trials.
- SFS-013–014: 32 seeded trials.
- Each experiment script uses an 8-worker thread pool. Batches run sequentially to avoid multiplying thread pools on Kaggle.

These are CPU synthetic experiments; this initial queue does not require a GPU. Later queue entries can add GPU workloads with explicit resource limits.

## Updating the queue
Add a batch only when its branch exists and its script path is valid. Use one entry per independently reviewable batch. Do not register arbitrary untrusted branches or scripts.
