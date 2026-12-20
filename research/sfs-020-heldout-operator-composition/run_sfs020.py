#!/usr/bin/env python3
"""SFS-020: composition generalisation to ordered operator sequences absent from source.

Source contains primitives, mixtures and single-step operators only. Targets
use multi-step operator sequences never present in the source library.
"""
from __future__ import annotations
import csv,json,os,time
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
G=np.linspace(-1.,1.,241); E=np.linspace(-1.,1.,601)
OPS=("tanh_add","product","absdiff","maximum")
TARGET={2:(("product","absdiff"),("maximum","tanh_add")),3:(("product","absdiff","maximum"),("maximum","product","tanh_add")),4:(("product","absdiff","maximum","tanh_add"),("maximum","product","absdiff","tanh_add")),5:(("product","absdiff","maximum","tanh_add","product"),("maximum","product","absdiff","tanh_add","maximum"))}
def norm(x): return (x-x.mean())/(x.std()+1e-8)
def primitives(r,x):
    a=r.uniform(1,4); b=r.uniform(-.7,.7); p=r.uniform(-np.pi,np.pi)
    return [norm(np.sin(a*np.pi*x+p)),norm(np.cos((a+.4)*np.pi*x-p)),norm(np.tanh((a+1)*(x-b))),norm(np.exp(-a*(x-b)**2)),norm(np.abs(x-b)),norm(np.maximum(0,x-b))]
def apply(op,a,b):
    if op=="tanh_add": return np.tanh(1.1*a+.8*b)
    if op=="product": return a*b
    if op=="absdiff": return np.abs(a-b)
    if op=="maximum": return np.maximum(a,b)
    raise ValueError(op)
def compose(P,r,seq):
    ids=r.choice(len(P),len(seq)+1,replace=False); z=P[ids[0]].copy()
    for op,i in zip(seq,ids[1:]): z=apply(op,z,P[i])
    return norm(z)
def nmse(y,p): return float(np.mean((y-p)**2)/(np.var(y)+1e-12))
def run(seed,depth):
    r=np.random.default_rng(seed*65537+depth*97); P=primitives(r,G); source=list(P)
    for _ in range(100): source.append(norm(r.normal(size=6)@np.asarray(P)))
    for op in OPS:
        for _ in range(24): source.append(compose(P,r,(op,)))
    source=np.asarray(source); seq=TARGET[depth][seed%2]; target=compose(P,r,seq)
    ix=np.sort(r.choice(len(G),36,replace=False)); obs=target[ix]+r.normal(0,.015,len(ix))
    basis=PCA(n_components=16,svd_solver="full").fit(source).components_
    coef=np.linalg.lstsq(basis[:,ix].T,obs,rcond=1e-7)[0]
    pp=np.asarray([np.interp(E,G,b) for b in basis]).T@coef
    pr=KernelRidge(alpha=1e-2,kernel="rbf",gamma=2).fit(G[ix,None],obs).predict(E[:,None])
    pl=make_pipeline(PolynomialFeatures(5),Ridge(alpha=1e-2)).fit(G[ix,None],obs).predict(E[:,None])
    truth=np.interp(E,G,target)
    return [dict(seed=seed,depth=depth,operator_sequence="->".join(seq),method=m,nmse=v,source_functions=len(source),observations=len(ix)) for m,v in (("pca_source_basis",nmse(truth,pp)),("rbf_kernel_ridge",nmse(truth,pr)),("polynomial_ridge_deg5",nmse(truth,pl)))]
def main():
    t=time.time(); rows=[z for s in range(32) for d in (2,3,4,5) for z in run(s,d)]
    os.makedirs("origin_results",exist_ok=True)
    with open("origin_results/sfs020.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary={}
    for d in (2,3,4,5):
        part=[r for r in rows if r["depth"]==d]
        summary[str(d)]={m:float(np.median([r["nmse"] for r in part if r["method"]==m])) for m in ("pca_source_basis","rbf_kernel_ridge","polynomial_ridge_deg5")}
        summary[str(d)]["pca_seed_wins_vs_rbf"]=sum(next(r["nmse"] for r in part if r["seed"]==s and r["method"]=="pca_source_basis")<next(r["nmse"] for r in part if r["seed"]==s and r["method"]=="rbf_kernel_ridge") for s in range(32))
    out={"experiment":"SFS-020","seeds":32,"depths":[2,3,4,5],"source_operator_sequences":"single-step only","target_operator_sequences":"ordered multi-step sequences excluded from source","median_nmse_by_depth":summary,"seconds":round(time.time()-t,2),"claim_limit":"synthetic compositional generalisation only; not primitive discovery or neural weight generation"}
    with open("origin_results/sfs020_summary.json","w") as f: json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2))
if __name__=="__main__": main()
