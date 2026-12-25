# Exp 59 (library vs fine-tuning the models it selects) on Kaggle

Settings: Accelerator **GPU T4 x2** (not TPU), Internet **on**, secret **ORIGIN_GH_TOKEN** attached.
For an unattended run use **Save Version → Save & Run All**.

~~~python
import os, subprocess
R = "/kaggle/working/Origin_exp59"
if os.path.isdir(R):   # keep checkpoints; only update the code
    subprocess.run(["git", "-C", R, "pull", "-q", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "exp59/equal-compute",
                    "https://github.com/fista2252/Origin.git", R], check=True)
%run {R}/kaggle/exp59.py
~~~

Downloads the 6 Exp 58 datasets again (~3 GB, same seeds, so the same episodes) and the ~17 pretrained models the library selected.
162 fine-tuning jobs at ~2.5 min each on 2 GPUs: expect **about 3.5 hours** (prep ~15 min included).
Results go to GitHub branch `results/exp59-kaggle` every 30 minutes and at the end. If the session dies, run the cell again: finished jobs are skipped.
