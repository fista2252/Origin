# Exp 60 (SFS atom suite) on Kaggle

Settings: Accelerator **GPU T4 x2** (not TPU), Internet **on**, secret **ORIGIN_GH_TOKEN** attached.
For an unattended run use **Save Version → Save & Run All**.

~~~python
import os, subprocess
R = "/kaggle/working/Origin_exp60"
if os.path.isdir(R):   # keep finished seeds; only update the code
    subprocess.run(["git", "-C", R, "pull", "-q", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "exp60/sfs-atoms",
                    "https://github.com/fista2252/Origin.git", R], check=True)
%run {R}/kaggle/exp60.py
~~~

No downloads (all data is synthetic). 24 seeds on 4 workers; expected about 1 hour.
Results go to GitHub branch `results/exp60-kaggle` every 30 minutes and at the end. If the session dies, run the cell again: finished seeds are skipped.
