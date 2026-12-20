"""Isolated, audited Exp56 d32 protocol-fix runner for Kaggle.

Run from the repository root:
    python kaggle/exp56_d32_runner.py

Ctrl+C detaches this monitor; worker processes continue. Rerun to reconnect.
All outputs use protocolfix-specific names; historical d32 files are untouched.
"""
import csv
import json
import os
import shutil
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
TAG = "protocolfix"


def output(gpu):
    return EXP / f"results_d32_{TAG}_gpu{gpu}.csv"


def diag(gpu):
    return EXP / f"donor_diagnostics_d32_{TAG}_gpu{gpu}.json"


def manifest(gpu):
    return EXP / f"execution_manifest_d32_{TAG}_gpu{gpu}.json"


def logpath(gpu):
    return BASE / f"exp56_d32_{TAG}_gpu{gpu}.log"


def pidpath(gpu):
    return BASE / f"exp56_d32_{TAG}_gpu{gpu}.pid"


def gpu_identity(gpu):
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,name", "--format=csv,noheader"],
        text=True,
    ).strip().split(",", 1)
    if len(raw) != 2:
        raise RuntimeError(f"Could not identify physical GPU {gpu}: {raw}")
    return raw[0].strip(), raw[1].strip()


def pid_is_worker(pid, gpu):
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        return str(EXP / "run.py") in cmd and f"_protocolfix_gpu{gpu}" in Path(f"/proc/{pid}/environ").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
    except (OSError, ProcessLookupError):
        return False


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def validate_worker(gpu):
    rows = read_rows(output(gpu))
    if len(rows) != EXPECTED[gpu]:
        raise RuntimeError(f"GPU{gpu}: expected {EXPECTED[gpu]} rows, found {len(rows)}")
    keys = [(r["seed"], r["family"], r["pos"], r["neg"], r["n"], r["draw"], r["method"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"GPU{gpu}: duplicate task/method rows detected")
    expected_seeds = {str(x) for x in WORKERS[gpu]}
    if {r["seed"] for r in rows} != expected_seeds:
        raise RuntimeError(f"GPU{gpu}: seed assignment mismatch")
    if not diag(gpu).is_file() or not manifest(gpu).is_file():
        raise RuntimeError(f"GPU{gpu}: missing diagnostics or execution manifest")
    m = json.loads(manifest(gpu).read_text())
    uuid, name = gpu_identity(gpu)
    if m.get("physical_gpu_uuid") != uuid or m.get("physical_gpu_name") != name:
        raise RuntimeError(f"GPU{gpu}: manifest physical GPU identity mismatch")
    if m.get("physical_gpu_index") != str(gpu) or m.get("donor_count") != 32:
        raise RuntimeError(f"GPU{gpu}: manifest configuration mismatch")
    log = logpath(gpu).read_text(errors="replace")
    if "EXECUTION AUDIT:" not in log or "COMPLETE:" not in log:
        raise RuntimeError(f"GPU{gpu}: required audit/completion markers missing")
    return rows


def start_or_attach(gpu, seeds):
    suffix = f"_{TAG}_gpu{gpu}"
    log = logpath(gpu)
    pidfile = pidpath(gpu)
    if output(gpu).exists() and len(read_rows(output(gpu))) == EXPECTED[gpu]:
        # A completed output is accepted only after all audit artifacts validate.
        validate_worker(gpu)
        print(f"[GPU{gpu}] validated completed checkpoint; no rerun.", flush=True)
        return None, None, log, True

    old_pid = int(pidfile.read_text()) if pidfile.exists() else 0
    if old_pid and pid_is_worker(old_pid, gpu):
        print(f"[GPU{gpu}] reconnected to worker PID {old_pid}.", flush=True)
        return old_pid, None, log, False

    uuid, name = gpu_identity(gpu)
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": uuid,
        "ORIGIN_PHYSICAL_GPU_INDEX": str(gpu),
        "ORIGIN_PHYSICAL_GPU_UUID": uuid,
        "ORIGIN_PHYSICAL_GPU_NAME": name,
        "ORIGIN_CIFAR_DIR": str(DATA),
        "ORIGIN_DONORS": "32",
        "ORIGIN_OUTPUT_SUFFIX": suffix,
        "PYTHONUNBUFFERED": "1",
    })
    log.parent.mkdir(parents=True, exist_ok=True)
    handle = log.open("a", buffering=1)
    proc = subprocess.Popen(
        [sys.executable, str(EXP / "run.py"), *map(str, seeds)],
        cwd=EXP, env=env, stdout=handle, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    handle.close()
    pidfile.write_text(str(proc.pid))
    print(f"[GPU{gpu}] started PID {proc.pid}; physical={name} {uuid}; seeds={seeds}.", flush=True)
    return proc.pid, proc, log, False


def main():
    if not DATA.is_dir() or not (DATA / "train.npz").is_file() or not (DATA / "test.npz").is_file():
        raise FileNotFoundError(f"CIFAR-10 train.npz/test.npz not found in {DATA}")
    if not (EXP / "run.py").is_file():
        raise FileNotFoundError(f"Missing {EXP / 'run.py'}")
    print("Protocol-fix d32 runner; outputs are isolated from historical d32.", flush=True)
    print("Git commit:", subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), flush=True)
    print("Physical GPUs:", [gpu_identity(i) for i in (0, 1)], flush=True)

    active, readers, completed = {}, {}, set()
    for gpu, seeds in WORKERS.items():
        pid, proc, log, done = start_or_attach(gpu, seeds)
        if done:
            completed.add(gpu)
        else:
            active[gpu] = (pid, proc)
            log.touch(exist_ok=True)
            reader = log.open("r")
            reader.seek(0, os.SEEK_END)
            readers[gpu] = reader

    print("Workers running. Ctrl+C detaches monitor; rerun this cell to reconnect.", flush=True)
    try:
        while active:
            for gpu, reader in readers.items():
                if reader.closed or gpu not in active:
                    continue
                for line in reader:
                    print(f"[GPU{gpu}] {line}", end="", flush=True)
            for gpu, (pid, proc) in list(active.items()):
                alive = proc.poll() is None if proc is not None else pid_is_worker(pid, gpu)
                if not alive:
                    if proc is not None and proc.returncode != 0:
                        raise RuntimeError(f"GPU{gpu} worker exited with code {proc.returncode}; inspect {logpath(gpu)}")
                    validate_worker(gpu)
                    active.pop(gpu)
                    readers[gpu].close()
                    completed.add(gpu)
                    print(f"[GPU{gpu}] worker outputs, diagnostics, manifest and log verified.", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nMonitor detached. Workers continue; rerun this script to reconnect.", flush=True)
        return
    finally:
        for reader in readers.values():
            if not reader.closed:
                reader.close()

    if completed != {0, 1}:
        raise RuntimeError(f"Incomplete workers: {sorted(completed)}")

    rows = validate_worker(0) + validate_worker(1)
    keys = [(r["seed"], r["family"], r["pos"], r["neg"], r["n"], r["draw"], r["method"]) for r in rows]
    if len(rows) != 1320 or len(set(keys)) != 1320:
        raise RuntimeError(f"Combined validation failed: {len(rows)} rows, {len(set(keys))} unique keys")
    if {r["seed"] for r in rows} != {"0", "1", "2"}:
        raise RuntimeError("Combined seed coverage is incomplete")

    combined = EXP / f"results_d32_{TAG}.csv"
    with combined.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    diagnostics = {}
    for gpu in (0, 1):
        diagnostics.update(json.loads(diag(gpu).read_text()))
        shutil.copy2(logpath(gpu), EXP / f"exp56_d32_{TAG}_gpu{gpu}.log")
    (EXP / f"donor_diagnostics_d32_{TAG}.json").write_text(json.dumps(diagnostics, indent=2))
    print(f"D32 PROTOCOL-FIX COMPLETE: {len(rows)} unique rows; seeds 0,1,2; both GPU identities audited.", flush=True)
    print("New isolated artifacts:", combined.name, f"donor_diagnostics_d32_{TAG}.json", flush=True)


if __name__ == "__main__":
    main()
