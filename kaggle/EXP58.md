# Exp 58 (real model library vs one foundation model) on Kaggle

Settings: Accelerator **GPU T4 x2** (not TPU), Internet **on**, secret **ORIGIN_GH_TOKEN** attached.
For an unattended run use **Save Version → Save & Run All**.

~~~python
import os, subprocess
R = "/kaggle/working/Origin_exp58"
if os.path.isdir(R):   # keep checkpoints; only update the code
    subprocess.run(["git", "-C", R, "pull", "-q", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "exp58/library-vs-foundation",
                    "https://github.com/fista2252/Origin.git", R], check=True)
%run {R}/kaggle/exp58.py
~~~

First run downloads 6 datasets (~3 GB, once) and 24 pretrained models from Hugging Face (~5 GB).
Results go to GitHub branch `results/exp58-kaggle` every 30 minutes and at the end. If the session dies, run the cell again: finished work is skipped.
