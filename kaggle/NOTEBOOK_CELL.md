## ORIGIN Kaggle runner — bootstrap cell

Confirm this notebook has the Kaggle Secret ORIGIN_GH_TOKEN, then paste and run this cell. It refreshes the runner from GitHub each time:

~~~python
from kaggle_secrets import UserSecretsClient
import os, shutil, subprocess

os.environ["ORIGIN_GH_TOKEN"] = UserSecretsClient().get_secret("ORIGIN_GH_TOKEN")
shutil.rmtree("/kaggle/working/origin-runner", ignore_errors=True)
subprocess.run([
    "git", "clone", "--depth", "1", "--branch", "infra/kaggle-runner",
    "https://github.com/fista2252/Origin.git",
    "/kaggle/working/origin-runner"
], check=True)
%run /kaggle/working/origin-runner/kaggle/runner.py
~~~

The runner pulls the registered research branches and publishes outputs to results/kaggle-<timestamp>. It never modifies main.
