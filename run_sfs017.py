#!/usr/bin/env python3
"""SFS-017: test whether a learned source basis supports held-out nonlinear compositions."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import csv,json,time,concurrent.futures
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
G=np.linspace(-1,1,201); E=np.linspace(-1,1,501)
def norm(y): return (y-y.mean())/(y.std()+1e-9)
def primitives(r):
    a=r.uniform(1,5); b=r.uniform(-.8,.8); p=r.uniform(-3,3)
    return [norm(np.sin(a*np.pi*G+p)),norm(np.cos(a*np.pi*G+p)),norm(np.tanh(a*(G-b))),norm(np.maximum(0,G-b)),norm(np.exp(-a*(G-b)**2)),norm(np.abs(G-b))]
def compose(A,ops,depth):
    z=A[ops[0]].copy()
    for i in range(depth):
        q=A[ops[(i+1)%len(ops)]]
        z=[np.tanh(1.3*z+.25*q),z*q,np.maximum(z,q),np.abs(z-q)][i%4]
    return norm(z)
def run(job):
    seed,depth=job
    r=np.random.default_rng(seed*31+depth); A=primitives(r)
    # Source library contains primitive mixtures and shallow compositions, never this held-out operator sequence.
    S=[]
    for _ in range(100):
        c=r.normal(size=6); S.append(norm(c@np.array(A)))
    for _ in range(40):
        ids=r.choice(6,3,False); S.append(compose(A,ids,1))
    S=np.array(S); target=compose(A,r.choice(6,4,False),depth)
    ix=np.sort(r.choice(len(G),32,False)); y=target[ix]+r.normal(0,.015,len(ix))
    B=PCA(n_components=12).fit(S).components_; bs=np.array([np.interp(G[ix],G,b) for b in B]).T; be=np.array([np.interp(E,G,b) for b in B]).T
    p=be@np.linalg.lstsq(bs,y,rcond=1e-7)[0]
    kr=KernelRidge(alpha=1e-3,kernel="rbf",gamma=2).fit(G[ix,None],y).predict(E[:,None])
    yy=np.interp(E,G,target); den=np.var(yy)+1e-12
    return [dict(seed=seed,depth=depth,method="pca",nmse=float(np.mean((yy-p)**2)/den)),dict(seed=seed,depth=depth,method="rbf",nmse=float(np.mean((yy-kr)**2)/den))]
if __name__=="__main__":
    t=time.time(); jobs=[(s,d) for s in range(32) for d in (1,2,3,4,5)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 2)) as ex: groups=list(ex.map(run,jobs))
    rows=[x for g in groups for x in g]; os.makedirs("origin_results",exist_ok=True)
    with open("origin_results/sfs017.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    summary={str(d):{m:float(np.median([x["nmse"] for x in rows if x["depth"]==d and x["method"]==m])) for m in ("pca","rbf")} for d in (1,2,3,4,5)}
    open("origin_results/sfs017_summary.json","w").write(json.dumps({"experiment":"SFS-017","seeds":32,"depths":[1,2,3,4,5],"median_nmse_by_depth":summary,"seconds":time.time()-t},indent=2))
    print(json.dumps(summary,indent=2))
