"""Exp56 d32 dual-T4 runner with live logs and interrupt-safe workers.

Run from the repository root on Kaggle:
    python kaggle/exp56_d32_runner.py

Workers are started in separate sessions. Interrupting this monitor does not
send SIGINT to the workers; rerunning the script reconnects to live workers.
"""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "56_donor_scaling"
DATA = Path(os.environ.get("ORIGIN_CIFAR_DIR", "/kaggle/working/origin_cifar10"))
BASE = Path("/kaggle/working")
WORKERS = {0: [0, 2], 1: [1]}
EXPECTED = {0: 880, 1: 440}


def pid_alive(pid):
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
        return b"run.py" in cmd
    except (OSError, ProcessLookupError):
        return False


def row_count(path):
    if not path.exists():
        return 0
    with path.open(newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def start_or_attach(gpu, seeds):
    suffix = f"_gpu{gpu}"
    output = EXP / f"results_d32{suffix}.csv"
    log_path = BASE / f"exp56_d32_gpu{gpu}.log"
    pid_path = BASE / f"exp56_d32_gpu{gpu}.pid"

    if row_count(output) == EXPECTED[gpu]:
        print(f"[GPU{gpu}] checkpoint already complete; not launching.", flush=True)
        return None, None, log_path, True

    old_pid = int(pid_path.read_text()) if pid_path.exists() else 0
    if old_pid and pid_alive(old_pid):
        print(f"[GPU{gpu}] reconnecting to existing worker PID {old_pid}.", flush=True)
        return old_pid, None, log_path, False

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "ORIGIN_CIFAR_DIR": str(DATA),
        "ORIGIN_DONORS": "32",
        "ORIGIN_OUTPUT_SUFFIX": suffix,
        "PYTHONUNBUFFERED": "1",
    })
    log = log_path.open("a", buffering=1)
    script = EXP / "run.py"
    p = subprocess.Popen(
        [sys.executable, str(script), *map(str, seeds)],
        cwd=EXP, env=env, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pid_path.write_text(str(p.pid))
    print(f"[GPU{gpu}] started PID {p.pid}, seeds {seeds}.", flush=True)
    return p.pid, p, log_path, False


def main():
    if not DATA.is_dir():
        raise FileNotFoundError(f"CIFAR-10 data folder not found: {DATA}")
    if not (DATA / "train.npz").is_file() or not (DATA / "test.npz").is_file():
        raise FileNotFoundError(f"Expected train.npz and test.npz inside {DATA}")
    if not EXP.joinpath("run.py").is_file():
        raise FileNotFoundError(f"Experiment script missing: {EXP / 'run.py'}")

    active = {}
    completed = set()
    readers = {}
    for gpu, seeds in WORKERS.items():
        pid, proc, log_path, done = start_or_attach(gpu, seeds)
        if done:
            completed.add(gpu)
            continue
        active[gpu] = (pid, proc)
        log_path.touch(exist_ok=True)
        readers[gpu] = log_path.open("r")
        readers[gpu].seek(0)

    print("\nLive experiment output (Ctrl+C detaches monitor; workers keep running):", flush=True)
    try:
        while active:
            for gpu, reader in list(readers.items()):
                for line in reader:
                    print(f"[GPU{gpu}] {line}", end="", flush=True)

            for gpu, (pid, proc) in list(active.items()):
                alive = proc.poll() is None if proc is not None else pid_alive(pid)
                if not alive:
                    active.pop(gpu)
                    readers[gpu].close()
                    count = row_count(EXP / f"results_d32_gpu{gpu}.csv")
                    log_text = (BASE / f"exp56_d32_gpu{gpu}.log").read_text(errors="replace")
                    bad_exit = proc is not None and proc.returncode != 0
                    if count != EXPECTED[gpu] or bad_exit or "COMPLETE:" not in log_text:
                        raise RuntimeError(
                            f"GPU {gpu} did not finish cleanly: {count}/{EXPECTED[gpu]} rows. "
                            f"Inspect /kaggle/working/exp56_d32_gpu{gpu}.log"
                        )
                    completed.add(gpu)
                    print(f"[GPU{gpu}] checkpoint verified: {count} rows.", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nMonitor interrupted. Workers are detached and continue running.", flush=True)
        print("Run this same runner again to reconnect; do not launch another experiment.", flush=True)
        return
    finally:
        for reader in readers.values():
            if not reader.closed:
                reader.close()

    if completed != {0, 1}:
        raise RuntimeError(f"Workers incomplete: {sorted(completed)}")

    rows = []
    diagnostics = {}
    for gpu in (0, 1):
        folder = EXP
        with (folder / f"results_d32_gpu{gpu}.csv").open(newline="") as f:
            rows.extend(csv.DictReader(f))
        with (folder / f"donor_diagnostics_d32_gpu{gpu}.json").open() as f:
            diagnostics.update(json.load(f))

    assert len(rows) == 1320, f"Expected 1320 total rows, got {len(rows)}"
    assert {int(r["seed"]) for r in rows} == {0, 1, 2}
    combined = EXP / "results_d32.csv"
    with combined.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (EXP / "donor_diagnostics_d32.json").write_text(json.dumps(diagnostics, indent=2))
    print(f"\nD32 COMPLETE: {len(rows)} rows; seeds 0, 1, 2 verified.", flush=True)
    print(f"Combined files saved in {EXP}", flush=True)


if __name__ == "__main__":
    main()
