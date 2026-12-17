#!/usr/bin/env python3
"""Recompute the frozen 32-unit covariance-pilot gate from per-seed CSV rows."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
SEEDS=("6201","6207","6213","6219")
METHODS=("isotropic","random_prior","weight_full","real")
def audit(path):
    groups=defaultdict(list)
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            if r["k"]=="32": groups[(r["dataset"],r["arch"],r["method"])].append(r)
    configs=sorted({(d,a) for d,a,_ in groups})
    out={"source_rows":sum(map(len,groups.values())),"seeds":list(SEEDS),"configurations":{}}
    for d,a in configs:
        vals={}
        for m in METHODS:
            by={r["seed"]:r for r in groups[(d,a,m)]}
            if set(by)!=set(SEEDS): raise ValueError(f"{d}/{a}/{m}: expected {SEEDS}, got {sorted(by)}")
            vals[m]={"per_seed_nmse":[float(by[s]["logit_nmse"]) for s in SEEDS],"per_seed_accuracy":[float(by[s]["accuracy"]) for s in SEEDS],"mean_nmse":sum(float(by[s]["logit_nmse"]) for s in SEEDS)/4,"mean_accuracy":sum(float(by[s]["accuracy"]) for s in SEEDS)/4}
        iso,rnd,full=(vals[m]["mean_nmse"] for m in ("isotropic","random_prior","weight_full"))
        acc=vals["weight_full"]["mean_accuracy"]>=vals["isotropic"]["mean_accuracy"]-.01
        ip=full<=.9*iso; rp=full<=.9*rnd
        out["configurations"][f"{d}/{a}"]={"methods":vals,"relative_nmse_change_vs_isotropic_pct":100*(full/iso-1),"relative_nmse_change_vs_random_pct":100*(full/rnd-1),"accuracy_noninferiority_pass":acc,"isotropic_nmse_pass":ip,"random_prior_nmse_pass":rp,"frozen_gate_pass":ip and rp and acc}
    out["overall_frozen_gate_pass"]=all(v["frozen_gate_pass"] for v in out["configurations"].values())
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("results_csv",type=Path); p.add_argument("--out",type=Path); a=p.parse_args()
    result=json.dumps(audit(a.results_csv),indent=2)+"\n"
    if a.out: a.out.write_text(result)
    print(result,end="")