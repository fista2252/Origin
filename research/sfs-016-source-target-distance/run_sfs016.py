#!/usr/bin/env python3
"""SFS-016: quantify transfer as source/target primitive-family overlap decreases."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import csv,json,time,concurrent.futures
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
G=np.linspace(-1,1,181); E=np.linspace(-1,1,401)
def norm(x): return (x-x.mean())/(x.std()+1e-9)
def atom(r,k):
    a=r.uniform(1,8); b=r.uniform(-.8,.8); p=r.uniform(-3,3)
    fs=[lambda:np.sin(a*np.pi*G+p),lambda:np.maximum(0,G-b),lambda:np.tanh(a*(G-b)),lambda:np.cos(a*np.pi*G+p),lambda:1/(1+np.exp(-a*(G-b))),lambda:np.exp(-a*(G-b)**2),lambda:np.abs(G-b),lambda:np.sign(np.sin(a*np.pi*G+p))]
    return norm(fs[k]())
def mix(r,families):
    A=np.array([atom(r,int(k)) for k in families]); c=r.normal(size=len(A)); return norm(c@A)
def one(job):
    seed,overlap,nsource=job
    r=np.random.default_rng(seed*100+overlap*7+nsource); source_fams=np.arange(4); target_fams=np.concatenate([np.arange(overlap),np.arange(4,8)[:4-overlap]])
    S=np.array([mix(r,source_fams) for _ in range(nsource)])
    y=mix(r,target_fams); ix=np.sort(r.choice(len(G),28,False)); ys=y[ix]+r.normal(0,.02,len(ix))
    B=PCA(n_components=10).fit(S).components_; bs=np.array([np.interp(G[ix],G,z) for z in B]).T; be=np.array([np.interp(E,G,z) for z in B]).T
    pred=be@np.linalg.lstsq(bs,ys,rcond=1e-7)[0]
    result=[dict(seed=seed,overlap=overlap,source_tasks=nsource,method="pca",nmse=float(np.mean((np.interp(E,G,y)-pred)**2)/(np.var(y)+1e-12)))]
    for name,m in [("rbf",KernelRidge(alpha=1e-3,kernel="rbf",gamma=2)),("polynomial",make_pipeline(PolynomialFeatures(14),Ridge(alpha=1e-3)))]:
        m.fit(G[ix,None],ys); p=m.predict(E[:,None]); result.append(dict(seed=seed,overlap=overlap,source_tasks=nsource,method=name,nmse=float(np.mean((np.interp(E,G,y)-p)**2)/(np.var(y)+1e-12))))
    return result
if __name__=="__main__":
    t=time.time(); jobs=[(s,o,n) for s in range(32) for o in (0,1,2,3,4) for n in (50,100,200)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 2)) as ex: groups=list(ex.map(one,jobs))
    rows=[x for g in groups for x in g]; os.makedirs("origin_results",exist_ok=True)
    with open("origin_results/sfs016.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    summary={}
    for o in (0,1,2,3,4):
        summary[str(o)]={m:float(np.median([x["nmse"] for x in rows if x["overlap"]==o and x["method"]==m])) for m in ("pca","rbf","polynomial")}
    open("origin_results/sfs016_summary.json","w").write(json.dumps({"experiment":"SFS-016","seeds":32,"conditions":len(jobs),"median_nmse_by_overlap":summary,"seconds":time.time()-t},indent=2))
    print(json.dumps(summary,indent=2))
