#!/usr/bin/env python3
"""ORIGIN Kaggle batch runner. Never writes to main."""
from __future__ import annotations
import argparse, datetime as dt, json, os, pathlib, platform, shutil, subprocess, sys, time

REPO = "https://github.com/fista2252/Origin.git"
ROOT = pathlib.Path("/kaggle/working") if pathlib.Path("/kaggle/working").exists() else pathlib.Path.cwd()
WORK, OUT = ROOT / "origin_kaggle_work", ROOT / "origin_kaggle_results"

def run(cmd, cwd=None, env=None, check=True):
    return subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None, env=env,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=check)

def load_queue():
    q = json.loads((pathlib.Path(__file__).with_name("queue.json")).read_text(encoding="utf-8"))
    if q.get("schema_version") != 1 or not q.get("batches"):
        raise ValueError("Invalid or empty queue")
    for item in q["batches"]:
        p = pathlib.PurePosixPath(item.get("script", ""))
        if not item.get("branch", "").startswith("research/"):
            raise ValueError("Only research/* branches may be executed")
        if p.is_absolute() or ".." in p.parts or not p.name.endswith(".py"):
            raise ValueError("Unsafe script path: " + str(p))
    return q

def ensure_dependencies():
    missing = []
    for module, package in (("numpy", "numpy"), ("sklearn", "scikit-learn")):
        try: __import__(module)
        except ImportError: missing.append(package)
    if missing:
        print("Installing:", ", ".join(missing), flush=True)
        run([sys.executable, "-m", "pip", "install", "-q", *missing])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    q = load_queue()
    print("ORIGIN queue:", q.get("description", "experiment batch"))
    for x in q["batches"]: print(" -", x["id"], x["branch"], x["script"])
    if args.dry_run:
        print("Queue validation passed; nothing executed or published.")
        return 0
    token = os.environ.get("ORIGIN_GH_TOKEN", "").strip()
    if not token: raise RuntimeError("Missing Kaggle Secret ORIGIN_GH_TOKEN")
    ensure_dependencies()
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    meta = {"run_id":run_id, "started_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "repo":"fista2252/Origin", "python":sys.version, "platform":platform.platform(),
        "status":"running", "batches":[]}
    started = time.time()

    # Batch scripts already parallelize seeds internally. Sequential batches prevent
    # multiplying worker pools and exhausting Kaggle memory.
    for item in q["batches"]:
        workdir = WORK / item["id"]
        if workdir.exists(): shutil.rmtree(workdir)
        print("\n=== START", item["id"], "===", flush=True)
        cloned = run(["git","clone","--depth","1","--branch",item["branch"],REPO,workdir], check=False)
        record = {"id":item["id"],"branch":item["branch"],"script":item["script"]}
        if cloned.returncode:
            record.update(status="clone_failed", log=cloned.stdout[-10000:])
            meta["batches"].append(record); continue
        script = workdir / item["script"]
        if not script.is_file():
            record.update(status="script_missing", log="Missing entrypoint: "+str(script))
            meta["batches"].append(record); continue
        source_commit = run(["git","rev-parse","HEAD"],cwd=workdir).stdout.strip()
        env = os.environ.copy()
        env.update({"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
                    "TOKENIZERS_PARALLELISM":"false"})
        t0 = time.time()
        result = run([sys.executable,script],cwd=workdir,env=env,check=False)
        (run_dir/(item["id"]+".log")).write_text(result.stdout,encoding="utf-8")
        produced=[]
        # Only collect files explicitly placed in the experiment output directory.
        output_root = workdir / item.get("output_dir", "origin_results")
        if output_root.is_dir():
            for path in output_root.rglob("*"):
                if path.is_file() and path.suffix.lower() in {".csv",".json",".txt",".md",".yaml",".yml"}:
                    rel=path.relative_to(workdir); dest=run_dir/item["id"]/rel
                    dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(path,dest)
                    produced.append(str(rel))
        record.update(status="completed" if result.returncode==0 and produced else "failed_or_no_outputs",
            return_code=result.returncode,source_commit=source_commit,
            seconds=round(time.time()-t0,2),produced_files=produced,
            log_file=item["id"]+".log",log_tail=result.stdout[-5000:])
        meta["batches"].append(record)
        print(result.stdout[-6000:],flush=True)
        print("=== END",item["id"],record["status"],"===",flush=True)

    meta["finished_utc"]=dt.datetime.now(dt.timezone.utc).isoformat()
    meta["elapsed_seconds"]=round(time.time()-started,2)
    meta["status"]="completed" if all(x["status"]=="completed" for x in meta["batches"]) else "partial_or_failed"
    (run_dir/"run_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    lines=["# ORIGIN Kaggle run "+run_id,"", "- Overall status: **"+meta["status"]+"**",
        "- Elapsed seconds: "+str(meta["elapsed_seconds"]),"",
        "| Batch | Branch | Status | Seconds | Files |","|---|---|---|---:|---:|"]
    for x in meta["batches"]:
        lines.append("| "+x["id"]+" | "+x["branch"]+" | "+x["status"]+" | "+str(x.get("seconds",0))+" | "+str(len(x.get("produced_files",[])))+" |")
    (run_dir/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

    publish=WORK/"publish"
    if publish.exists(): shutil.rmtree(publish)
    cloned=run(["git","clone","--depth","1","--branch","main",REPO,publish],check=False)
    if cloned.returncode: raise RuntimeError("Could not clone main: "+cloned.stdout[-3000:])
    result_branch="results/kaggle-"+run_id.lower()
    run(["git","switch","-c",result_branch],cwd=publish)
    dest=publish/"kaggle-results"/run_id
    shutil.copytree(run_dir,dest)
    run(["git","config","user.name","ORIGIN Kaggle Runner"],cwd=publish)
    run(["git","config","user.email","origin-kaggle-runner@users.noreply.github.com"],cwd=publish)
    run(["git","add","kaggle-results/"+run_id],cwd=publish)
    commit=run(["git","commit","-m","Add Kaggle experiment results "+run_id],cwd=publish,check=False)
    if commit.returncode: raise RuntimeError("Git commit failed: "+commit.stdout[-3000:])
    askpass=WORK/"git-askpass.sh"
    askpass.write_text('#!/bin/sh\ncase "$1" in\n*Username*) echo x-access-token ;;\n*) printf "%s" "$ORIGIN_GH_TOKEN" ;;\nesac\n',encoding="utf-8")
    askpass.chmod(0o700)
    push_env=os.environ.copy()
    push_env.update({"GIT_ASKPASS":str(askpass),"GIT_TERMINAL_PROMPT":"0","ORIGIN_GH_TOKEN":token})
    pushed=run(["git","push","https://github.com/fista2252/Origin.git",result_branch],cwd=publish,env=push_env,check=False)
    askpass.unlink(missing_ok=True)
    if pushed.returncode: raise RuntimeError("GitHub push failed; verify token Contents read/write. "+pushed.stdout[-4000:])
    print("\nPUBLISHED https://github.com/fista2252/Origin/tree/"+result_branch+"/kaggle-results/"+run_id)
    print("Overall status:",meta["status"])
    return 0 if meta["status"]=="completed" else 2

if __name__=="__main__":
    raise SystemExit(main())
