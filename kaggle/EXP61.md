# Exp 61 (K1 neuron codebook) on Kaggle

Settings: Accelerator **GPU T4 x2** (not TPU), Internet **on**, secret **ORIGIN_GH_TOKEN** attached.
For an unattended run use **Save Version → Save & Run All**.

~~~python
import os, subprocess
R = "/kaggle/working/Origin_exp61"
if os.path.isdir(R):   # keep finished populations; only update the code
    subprocess.run(["git", "-C", R, "pull", "-q", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "exp61/neuron-codebook",
                    "https://github.com/fista2252/Origin.git", R], check=True)
%run {R}/kaggle/exp61.py
~~~

Downloads Fashion-MNIST and CIFAR-10 (~200 MB, once). 2 datasets x 3 populations of 50 MLPs, one dataset per GPU; expected 30-60 minutes.
Results go to GitHub branch `results/exp61-kaggle` every 30 minutes and at the end. If the session dies, run the cell again: finished populations are skipped.
