"""Exp 58 (real model library vs one foundation model) on Kaggle 2 x T4. Run from the cell in kaggle/EXP58.md.

1. prep: downloads 6 target datasets once (~3 GB) into /kaggle/working/exp58/data, resized to 224.
2. extract: frozen features of 24 timm models, half per GPU (models download from Hugging Face).
3. eval (CPU) and fine-tuning of DINOv2-B (both GPUs) run in parallel.
4. Pushes results to GitHub branch results/exp58-kaggle every 30 minutes and at the end (secret ORIGIN_GH_TOKEN, never printed).
Rerunning the cell resumes: finished files and episodes are skipped.
"""
import base64, csv, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "58_library_vs_foundation"
WORK = Path("/kaggle/working"); BRANCH = "results/exp58-kaggle"
PUSH_EVERY = 30 * 60


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def push(final=False):
    files = sorted(p for p in EXP.glob("*") if p.suffix in (".csv", ".log"))
    if not files:
        return
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("ORIGIN_GH_TOKEN")
    auth = "AUTHORIZATION: basic " + base64.b64encode(f"x-access-token:{tok}".encode()).decode()
    wt = WORK / "exp58_push"
    subprocess.run(["rm", "-rf", str(wt)]); subprocess.run(["git", "-C", str(REPO), "worktree", "prune"], capture_output=True)
    exists = subprocess.run(["git", "-C", str(REPO), "-c", f"http.extraheader={auth}", "fetch", "-q", "origin",
                             f"{BRANCH}:refs/remotes/origin/{BRANCH}"], capture_output=True).returncode == 0
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "-q", "-B", "exp58-push", str(wt), f"origin/{BRANCH}" if exists else "HEAD"],
                   check=True, capture_output=True)
    dest = wt / "experiments" / EXP.name; dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        (dest / f.name).write_bytes(f.read_bytes())
    meta = sorted((WORK / "exp58" / "feats").glob("*.json"))   # per-model params / dim / time
    if meta:
        (dest / "model_meta.csv").write_text("model,json\n" + "".join(f"{m.stem},{m.read_text().replace(',', ';')}\n" for m in meta))
    g = ["git", "-C", str(wt), "-c", "user.name=ORIGIN Kaggle Runner", "-c", "user.email=origin-kaggle@users.noreply.github.com"]
    subprocess.run(g + ["add", "-f", f"experiments/{EXP.name}"], check=True)
    if subprocess.run(g + ["diff", "--cached", "--quiet"]).returncode == 0:
        print("push: nothing new", flush=True); return
    subprocess.run(g + ["commit", "-q", "-m", "Exp58 " + ("final results" if final else "checkpoint") + time.strftime(" %Y-%m-%dT%H:%MZ", time.gmtime())], check=True)
    r = subprocess.run(["git", "-C", str(wt), "-c", f"http.extraheader={auth}", "push", "-q", "origin", f"exp58-push:refs/heads/{BRANCH}"], capture_output=True, text=True)
    print("push:", "ok ->" if r.returncode == 0 else "FAILED ->", BRANCH, flush=True)
    if r.returncode:
        print(r.stderr.replace(tok, "***")[-500:], flush=True)


def merge():
    rows = []
    for p in sorted(EXP.glob("results_*.csv")):
        rows += list(csv.DictReader(open(p)))
    if rows:
        with open(EXP / "results.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return len(rows)


def start(name, args, gpu=None):
    env = dict(os.environ, ORIGIN_WORK=str(WORK / "exp58"), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1",
               CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu), ORIGIN_OUTPUT_SUFFIX="" if gpu is None else f"_gpu{gpu}")
    log = open(EXP / f"exp58_{name}.log", "a")
    p = subprocess.Popen([sys.executable, str(EXP / "run.py"), *args], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(EXP))
    print(f"started {name} (pid {p.pid})", flush=True)
    return name, p


def wait(procs, last_push):
    t = time.time()
    while any(p.poll() is None for _, p in procs):
        time.sleep(20)
        if time.time() - t < 300:
            continue
        t = time.time()
        print(time.strftime("%H:%M"), "| RAM used/free GB:", sh("free -g | awk 'NR==2{print $3\"/\"$7}'"),
              "| GPU MiB:", sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/"),
              "| disk free:", sh("df -h /kaggle/working | awk 'NR==2{print $4}'"), flush=True)
        for n, _ in procs:
            print(f"  {n}:", sh(f"tail -1 '{EXP}/exp58_{n}.log'")[:200], flush=True)
        if time.time() - last_push > PUSH_EVERY:
            merge(); push(); last_push = time.time()
    codes = {n: p.returncode for n, p in procs}
    for n, c in codes.items():
        if c:
            print(f"--- {n} FAILED, log tail ---\n" + sh(f"tail -25 '{EXP}/exp58_{n}.log'"), flush=True)
    return codes, last_push


def main():
    try:
        import timm  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)
    print(sh("nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader"), flush=True)
    last = time.time(); codes = {}
    phases = [lambda: [start("prep", ["prep"])],
              lambda: [start("extract_gpu0", ["extract", "0", "2"], 0), start("extract_gpu1", ["extract", "1", "2"], 1)],
              lambda: [start("eval", ["eval"]), start("ft_gpu0", ["finetune", "0", "2"], 0), start("ft_gpu1", ["finetune", "1", "2"], 1)]]
    for phase in phases:
        c, last = wait(phase(), last); codes.update(c)
        if any(c.values()):
            merge(); push()
            raise SystemExit("A step failed (see log tail above). Fix or rerun the cell: finished work is skipped.")
    n = merge()
    print("exit codes:", codes, "| rows:", n, flush=True)
    push(final=True)
    print(f"DONE: {n} rows. Results on GitHub branch {BRANCH}.", flush=True)


if __name__ == "__main__":
    main()
