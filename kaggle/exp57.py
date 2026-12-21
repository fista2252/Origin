"""Exp 57 (ceiling + donor diversity) on Kaggle 2 x T4. Run from the cell in kaggle/EXP57.md.

1. Reuses /kaggle/working/origin_cifar10; downloads CIFAR-100 and SVHN train once into /kaggle/working/origin_extra.
2. Runs experiments/57_ceiling_diversity/run.py: seeds 0+2 on GPU 0, seeds 1+3 on GPU 1, checkpointed per task.
3. Pushes results to GitHub branch results/exp57-kaggle every 30 minutes and at the end (token from secret ORIGIN_GH_TOKEN, never printed).
"""
import base64, csv, io, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "57_ceiling_diversity"
WORK = Path("/kaggle/working"); DATA = WORK / "origin_cifar10"; EXTRA = WORK / "origin_extra"
BRANCH = "results/exp57-kaggle"
SHARDS = {0: [0, 2], 1: [1, 3]}
PER_SEED = 11 * 152
PUSH_EVERY = 30 * 60
HF = "https://huggingface.co/api/datasets/"


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def parquet_npz(url, out, label):
    import numpy as np, pyarrow.parquet as pq
    from PIL import Image
    print("downloading", url.split("/datasets/")[1], flush=True)
    t = pq.read_table(io.BytesIO(urllib.request.urlopen(url, timeout=900).read())).to_pydict()
    img = next(k for k, v in t.items() if isinstance(v[0], dict) and "bytes" in v[0])
    x = np.stack([np.array(Image.open(io.BytesIO(im["bytes"])).convert("RGB")) for im in t[img]]).astype(np.uint8)
    np.savez(out, x=x, y=np.array(t[label], np.int64))
    print("saved", out, x.shape, flush=True)


def ensure_data():
    DATA.mkdir(parents=True, exist_ok=True); EXTRA.mkdir(parents=True, exist_ok=True)
    jobs = [(HF + "uoft-cs/cifar10/parquet/plain_text/train/0.parquet", DATA / "train.npz", "label"),
            (HF + "uoft-cs/cifar10/parquet/plain_text/test/0.parquet", DATA / "test.npz", "label"),
            (HF + "uoft-cs/cifar100/parquet/cifar100/train/0.parquet", EXTRA / "cifar100.npz", "coarse_label"),
            (HF + "ufldl-stanford/svhn/parquet/cropped_digits/train/0.parquet", EXTRA / "svhn.npz", "label")]
    for url, out, label in jobs:
        if out.is_file():
            print("reusing", out, flush=True)
        else:
            parquet_npz(url, out, label)


def push(final=False):
    files = sorted(p for p in EXP.glob("*") if p.suffix in (".csv", ".json", ".log"))
    if not files:
        return
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("ORIGIN_GH_TOKEN")
    auth = "AUTHORIZATION: basic " + base64.b64encode(f"x-access-token:{tok}".encode()).decode()
    wt = WORK / "exp57_push"
    subprocess.run(["rm", "-rf", str(wt)]); subprocess.run(["git", "-C", str(REPO), "worktree", "prune"], capture_output=True)
    exists = subprocess.run(["git", "-C", str(REPO), "-c", f"http.extraheader={auth}", "fetch", "-q", "origin",
                             f"{BRANCH}:refs/remotes/origin/{BRANCH}"], capture_output=True).returncode == 0
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "-q", "-B", "exp57-push", str(wt), f"origin/{BRANCH}" if exists else "HEAD"],
                   check=True, capture_output=True)
    dest = wt / "experiments" / "57_ceiling_diversity"; dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        (dest / f.name).write_bytes(f.read_bytes())
    g = ["git", "-C", str(wt), "-c", "user.name=ORIGIN Kaggle Runner", "-c", "user.email=origin-kaggle@users.noreply.github.com"]
    subprocess.run(g + ["add", "-f", "experiments/57_ceiling_diversity"], check=True)
    if subprocess.run(g + ["diff", "--cached", "--quiet"]).returncode == 0:
        print("push: nothing new", flush=True); return
    subprocess.run(g + ["commit", "-q", "-m", "Exp57 " + ("final results" if final else "checkpoint") + time.strftime(" %Y-%m-%dT%H:%MZ", time.gmtime())], check=True)
    r = subprocess.run(["git", "-C", str(wt), "-c", f"http.extraheader={auth}", "push", "-q", "origin", f"exp57-push:refs/heads/{BRANCH}"], capture_output=True, text=True)
    print("push:", "ok ->" if r.returncode == 0 else "FAILED ->", BRANCH, flush=True)
    if r.returncode:
        print(r.stderr.replace(tok, "***")[-500:], flush=True)


def merge():
    rows, diag = [], {}
    for g in SHARDS:
        p = EXP / f"results_gpu{g}.csv"
        if p.exists():
            rows += list(csv.DictReader(open(p)))
        d = EXP / f"donor_diagnostics_gpu{g}.json"
        if d.exists():
            diag.update(json.loads(d.read_text()))
    if rows:
        with open(EXP / "results.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        (EXP / "donor_diagnostics.json").write_text(json.dumps(diag, indent=1))
    return len(rows)


def plan_shards():
    done, owner = {}, {}
    for g in SHARDS:
        p = EXP / f"results_gpu{g}.csv"
        if p.exists():
            for r in csv.DictReader(open(p)):
                s = int(r["seed"]); owner[s] = g; done[s] = done.get(s, 0) + 1
    plan = {g: [] for g in SHARDS}
    for g, seeds in SHARDS.items():
        for s in seeds:
            if done.get(s, 0) < PER_SEED:
                plan[owner.get(s, g)].append(s)
    return {g: s for g, s in plan.items() if s}


def main():
    ensure_data()
    shards = plan_shards()
    print(sh("nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader"), flush=True)
    procs = {}
    for gpu, seeds in shards.items():
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ORIGIN_OUTPUT_SUFFIX=f"_gpu{gpu}", ORIGIN_CIFAR_DIR=str(DATA),
                   ORIGIN_EXTRA_DIR=str(EXTRA), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1")
        log = open(EXP / f"exp57_gpu{gpu}.log", "a")
        procs[gpu] = subprocess.Popen([sys.executable, str(EXP / "run.py"), *map(str, seeds)], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(EXP))
        print(f"GPU {gpu}: seeds {seeds}, pid {procs[gpu].pid}", flush=True)
    last_push = time.time()
    while any(p.poll() is None for p in procs.values()):
        time.sleep(300)
        print(time.strftime("%H:%M"), "| RAM used/free GB:", sh("free -g | awk 'NR==2{print $3\"/\"$7}'"),
              "| GPU MiB:", sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/"), flush=True)
        for g in procs:
            print(f"  gpu{g}:", sh(f"tail -1 '{EXP}/exp57_gpu{g}.log'")[:160], flush=True)
        if time.time() - last_push > PUSH_EVERY:
            merge(); push(); last_push = time.time()
    codes = {g: p.returncode for g, p in procs.items()}
    n = merge(); total = PER_SEED * 4
    print("exit codes:", codes, "| rows:", n, "of", total, flush=True)
    push(final=n == total)
    if any(codes.values()):
        for g in procs:
            print(f"--- gpu{g} log tail ---\n" + sh(f"tail -25 '{EXP}/exp57_gpu{g}.log'"), flush=True)
        raise SystemExit("A worker failed. Rerun the cell: finished tasks are skipped.")
    print(f"DONE: {n} rows. Results on GitHub branch {BRANCH}.", flush=True)


if __name__ == "__main__":
    main()
