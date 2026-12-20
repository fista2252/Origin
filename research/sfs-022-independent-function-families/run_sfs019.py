#!/usr/bin/env python3
"""SFS-019: blind transfer across independently sampled primitive instances.

Source and target functions share no sampled primitive parameters, phases, or
coefficients. PCA is fitted only on source functions; target fitting sees 36
noisy observations. Synthetic falsification test, not neural atom discovery.
"""
from __future__ import annotations
import csv, json, os, time
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

GRID=np.linspace(-1.,1.,241); EVAL=np.linspace(-1.,1.,601); SHIFTS=(0.,1.5,3.)
def norm(y): return (y-y.mean())/(y.std()+1e-8)
def primitive(rng,x,shift):
    k=int(rng.integers(0,4))
    if k==0: return norm(np.sin(rng.uniform(1+shift,4+shift)*np.pi*x+rng.uniform(-np.pi,np.pi)))
    if k==1:
        a,b=rng.uniform(.8,3.),rng.uniform(-.7,.7); return norm(np.tanh(a*(x-b)))
    if k==2:
        c,w=rng.uniform(-.8,.8),rng.uniform(.12,.5); return norm(np.exp(-.5*((x-c)/w)**2))
    return norm(np.abs(x-rng.uniform(-.8,.8)))
def make_function(rng,x,shift):
    p=[primitive(rng,x,shift) for _ in range(4)]; w=rng.normal(size=4); mode=int(rng.integers(0,3))
    if mode==0: y=sum(a*b for a,b in zip(w,p))
    elif mode==1: y=np.tanh(.9*p[0]+.7*p[1])+.35*p[2]*p[3]
    else: y=np.abs(p[0]-p[1])+.4*np.maximum(p[2],p[3])
    return norm(y)
def nmse(y,p): return float(np.mean((y-p)**2)/(np.var(y)+1e-12))
def run(seed,shift):
    rng=np.random.default_rng(seed*1009+int(shift*100))
    sr=np.random.default_rng(seed*7919+17); tr=np.random.default_rng(seed*104729+int(shift*1000)+31)
    source=np.asarray([make_function(sr,GRID,0.) for _ in range(180)])
    target=make_function(tr,GRID,shift)
    ix=np.sort(rng.choice(len(GRID),36,replace=False)); obs=target[ix]+rng.normal(0,.02,len(ix))
    pca=PCA(n_components=16,svd_solver="full").fit(source); basis=pca.components_
    coef=np.linalg.lstsq(basis[:,ix].T,obs,rcond=1e-7)[0]
    pp=np.asarray([np.interp(EVAL,GRID,b) for b in basis]).T@coef
    pr=KernelRidge(alpha=1e-2,kernel="rbf",gamma=2.).fit(GRID[ix,None],obs).predict(EVAL[:,None])
    pl=make_pipeline(PolynomialFeatures(5),Ridge(alpha=1e-2)).fit(GRID[ix,None],obs).predict(EVAL[:,None])
    truth=np.interp(EVAL,GRID,target)
    return [dict(seed=seed,frequency_shift=shift,method=m,nmse=v,source_functions=180,observations=36)
            for m,v in (("pca_source_basis",nmse(truth,pp)),("rbf_kernel_ridge",nmse(truth,pr)),("polynomial_ridge_deg5",nmse(truth,pl)))]
def main():
    t=time.time(); rows=[r for s in range(32) for d in SHIFTS for r in run(s,d)]
    os.makedirs("origin_results",exist_ok=True)
    with open("origin_results/sfs019.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary={}
    for d in SHIFTS:
        part=[r for r in rows if r["frequency_shift"]==d]
        summary[str(d)]={m:float(np.median([r["nmse"] for r in part if r["method"]==m])) for m in ("pca_source_basis","rbf_kernel_ridge","polynomial_ridge_deg5")}
        summary[str(d)]["pca_seed_wins_vs_rbf"]=sum(next(r["nmse"] for r in part if r["seed"]==s and r["method"]=="pca_source_basis")<next(r["nmse"] for r in part if r["seed"]==s and r["method"]=="rbf_kernel_ridge") for s in range(32))
    out={"experiment":"SFS-019","design":"independent source/target primitive instances; no shared parameters or target labels in source basis","seeds":32,"source_functions_per_seed":180,"frequency_shifts":list(SHIFTS),"observations_per_target":36,"median_nmse_by_shift":summary,"seconds":round(time.time()-t,2),"claim_limit":"synthetic function transfer only; not automatic atom discovery or neural weight generation"}
    with open("origin_results/sfs019_summary.json","w") as f: json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2))
if __name__=="__main__": main()
