"""Exp 56, 64 donors, on Kaggle (2 x T4). Run from the notebook cell in kaggle/EXP56_D64.md.

What it does:
1. Reuses /kaggle/working/origin_cifar10/{train,test}.npz (downloads them from Hugging Face only if missing).
2. Runs experiments/56_donor_scaling/run.py with ORIGIN_DONORS=64: seeds 0+2 on GPU 0, seed 1 on GPU 1.
   Each worker checkpoints after every target task, so rerunning this file resumes instead of restarting.
3. Every 30 minutes, and at the end, pushes the result files to GitHub branch results/exp56-d64-kaggle.
   The token comes from the Kaggle secret ORIGIN_GH_TOKEN and is never printed.
"""
import base64, csv, io, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "56_donor_scaling"
DATA = Path("/kaggle/working/origin_cifar10")
WORK = Path("/kaggle/working")
BRANCH = "results/exp56-d64-kaggle"
SHARDS = {0: [0, 2], 1: [1]}  # first run; plan_shards() rebalances on reruns
PUSH_EVERY = 30 * 60


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def ensure_cifar():
    if (DATA / "train.npz").is_file() and (DATA / "test.npz").is_file():
        print("CIFAR-10: reusing", DATA, flush=True)
        return
    import numpy as np, pyarrow.parquet as pq
    from PIL import Image
    DATA.mkdir(parents=True, exist_ok=True)
    base = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/"
    for split, fname in (("train", "train-00000-of-00001.parquet"), ("test", "test-00000-of-00001.parquet")):
        print("CIFAR-10: downloading", split, flush=True)
        t = pq.read_table(io.BytesIO(urllib.request.urlopen(base + fname, timeout=600).read())).to_pydict()
        x = np.stack([np.array(Image.open(io.BytesIO(im["bytes"])).convert("RGB")) for im in t["img"]]).astype(np.uint8)
        np.savez(DATA / f"{split}.npz", x=x, y=np.array(t["label"], np.int64))
    print("CIFAR-10: saved to", DATA, flush=True)


def push(final=False):
    """Commit d64 outputs to BRANCH in a throwaway worktree, so the run's own checkout is untouched."""
    files = sorted(p for p in EXP.glob("*d64*") if not p.name.endswith(".tmp"))
    if not files:
        return
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("ORIGIN_GH_TOKEN")
    auth = "AUTHORIZATION: basic " + base64.b64encode(f"x-access-token:{tok}".encode()).decode()
    git = ["git", "-C", str(REPO), "-c", f"http.extraheader={auth}"]
    wt = WORK / "exp56_d64_push"
    subprocess.run(["rm", "-rf", str(wt)])
    subprocess.run(["git", "-C", str(REPO), "worktree", "prune"], capture_output=True)
    exists = subprocess.run(git + ["fetch", "-q", "origin", f"{BRANCH}:refs/remotes/origin/{BRANCH}"], capture_output=True).returncode == 0
    start = f"origin/{BRANCH}" if exists else "HEAD"
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "-q", "-B", "d64-push", str(wt), start], check=True, capture_output=True)
    dest = wt / "experiments" / "56_donor_scaling"
    for f in files:
        (dest / f.name).write_bytes(f.read_bytes())
    g = ["git", "-C", str(wt), "-c", "user.name=ORIGIN Kaggle Runner", "-c", "user.email=origin-kaggle@users.noreply.github.com"]
    subprocess.run(g + ["add", "-f", "experiments/56_donor_scaling"], check=True)
    if subprocess.run(g + ["diff", "--cached", "--quiet"]).returncode == 0:
        print("push: nothing new", flush=True)
        return
    msg = "Exp56 d64 " + ("final results" if final else "checkpoint") + time.strftime(" %Y-%m-%dT%H:%MZ", time.gmtime())
    subprocess.run(g + ["commit", "-q", "-m", msg], check=True)
    r = subprocess.run(["git", "-C", str(wt), "-c", f"http.extraheader={auth}", "push", "-q", "origin", f"d64-push:refs/heads/{BRANCH}"], capture_output=True, text=True)
    print("push:", "ok ->" if r.returncode == 0 else "FAILED ->", BRANCH, flush=True)
    if r.returncode:
        print(r.stderr.replace(tok, "***")[-500:], flush=True)


def merge():
    rows = []
    for g in SHARDS:
        p = EXP / f"results_d64_gpu{g}.csv"
        if p.exists():
            rows += list(csv.DictReader(open(p)))
    if not rows:
        return 0
    with open(EXP / "results_d64.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    diag = {}
    for g in SHARDS:
        p = EXP / f"donor_diagnostics_d64_gpu{g}.json"
        if p.exists():
            diag.update(json.loads(p.read_text()))
    (EXP / "donor_diagnostics_d64.json").write_text(json.dumps(diag, indent=1))
    return len(rows)


def plan_shards():
    """A seed already started in results_d64_gpuN.csv stays on GPU N (its checkpoint lives there);
    finished seeds are dropped; the rest go to the GPU with less work."""
    done, owner = {}, {}
    for g in SHARDS:
        p = EXP / f"results_d64_gpu{g}.csv"
        if p.exists():
            for r in csv.DictReader(open(p)):
                s = int(r["seed"]); owner[s] = g; done[s] = done.get(s, 0) + 1
    plan = {g: [] for g in SHARDS}
    for s in (0, 1, 2):
        if done.get(s, 0) >= 440:
            continue
        g = owner.get(s, min(plan, key=lambda k: len(plan[k])))
        plan[g].append(s)
    return {g: s for g, s in plan.items() if s}


def main():
    ensure_cifar()
    shards = plan_shards()
    if not shards:
        print("All seeds already complete.", flush=True)
    print(sh("nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader"), flush=True)
    procs = {}
    for gpu, seeds in shards.items():
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ORIGIN_DONORS="64", ORIGIN_OUTPUT_SUFFIX=f"_gpu{gpu}",
                   ORIGIN_CIFAR_DIR=str(DATA), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1")
        log = open(EXP / f"exp56_d64_gpu{gpu}.log", "a")
        procs[gpu] = subprocess.Popen([sys.executable, str(EXP / "run.py"), *map(str, seeds)], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(EXP))
        print(f"GPU {gpu}: seeds {seeds}, pid {procs[gpu].pid}", flush=True)
    last_push = time.time()
    while any(p.poll() is None for p in procs.values()):
        time.sleep(300)
        print(time.strftime("%H:%M"), "| RAM used/free GB:", sh("free -g | awk 'NR==2{print $3\"/\"$7}'"),
              "| GPU MiB:", sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/"), flush=True)
        for g in procs:
            print(f"  gpu{g}:", sh(f"tail -1 '{EXP}/exp56_d64_gpu{g}.log'")[:160], flush=True)
        if time.time() - last_push > PUSH_EVERY:
            merge(); push(); last_push = time.time()
    codes = {g: p.returncode for g, p in procs.items()}
    n = merge()
    print("exit codes:", codes, "| rows:", n, "of 1320", flush=True)
    push(final=all(c == 0 for c in codes.values()) and n == 1320)
    if any(codes.values()):
        for g in procs:
            print(f"--- gpu{g} log tail ---\n" + sh(f"tail -25 '{EXP}/exp56_d64_gpu{g}.log'"), flush=True)
        raise SystemExit("A worker failed. Rerun the cell: finished tasks are checkpointed and will be skipped.")
    print("DONE: 1320 rows. Results are on GitHub branch", BRANCH, "and in", EXP, flush=True)


if __name__ == "__main__":
    main()
