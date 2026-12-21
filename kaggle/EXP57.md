# Exp 57 (ceiling + donor diversity) on Kaggle

Settings: Accelerator **GPU T4 x2** (not TPU), Internet **on**, secret **ORIGIN_GH_TOKEN** attached.
For an unattended run use **Save Version → Save & Run All**.

~~~python
import os, subprocess
R = "/kaggle/working/Origin_exp57"
if os.path.isdir(R):   # keep checkpoints; only update the code
    subprocess.run(["git", "-C", R, "pull", "-q", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "exp57/ceiling-diversity",
                    "https://github.com/fista2252/Origin.git", R], check=True)
%run {R}/kaggle/exp57.py
~~~

First run downloads CIFAR-100 (~130 MB) and SVHN train (~250 MB) once; CIFAR-10 is reused.
Results go to GitHub branch `results/exp57-kaggle` every 30 minutes and at the end. If the session dies, run the cell again.
