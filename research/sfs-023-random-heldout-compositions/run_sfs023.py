#!/usr/bin/env python3
"""SFS-023: broad random held-out operator sequences rather than two templates per depth."""
import os,csv,json,time
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
OPS=("tanh_add","product","absdiff","maximum")
G=np.linspace(-1,1,241);E=np.linspace(-1,1,601)
def norm(x):return (x-x.mean())/(x.std()+1e-8)
def apply(o,a,b):
 return {"tanh_add":lambda:np.tanh(1.1*a+.8*b),"product":lambda:a*b,"absdiff":lambda:np.abs(a-b),"maximum":lambda:np.maximum(a,b)}[o]()
def main():
 t=time.time();rows=[]
 for s in range(32):
  r=np.random.default_rng(12000+s)
  P=[norm(np.sin(a*np.pi*G+p)) for a,p in [(1.3,.2),(2.1,1.1),(3.2,-.7)]]
  P += [norm(np.tanh(a*(G-b))) for a,b in [(2.2,-.3),(3.1,.4),(1.4,.1)]]
  source=list(P)
  for op in OPS:
   for _ in range(30):
    a,b=r.choice(len(P),2,replace=False);source.append(norm(apply(op,P[a],P[b])))
  S=np.asarray(source);seen=set()
  for depth in (2,3,4,5):
   for j in range(8):
    seq=tuple(r.choice(OPS,size=depth))
    key=(depth,seq)
    if key in seen:seq=tuple(OPS[(j+k+s)%4] for k in range(depth))
    seen.add((depth,seq))
    ids=r.choice(len(P),depth+1,replace=False);z=P[ids[0]].copy()
    for op,i in zip(seq,ids[1:]):z=apply(op,z,P[i])
    y=norm(z);ix=np.sort(r.choice(len(G),36,replace=False));obs=y[ix]+r.normal(0,.015,len(ix))
    B=PCA(n_components=12,svd_solver="full").fit(S).components_;c=np.linalg.lstsq(B[:,ix].T,obs,rcond=1e-7)[0]
    pp=np.asarray([np.interp(E,G,b) for b in B]).T@c
    rb=KernelRidge(alpha=.01,kernel="rbf",gamma=2).fit(G[ix,None],obs).predict(E[:,None])
    truth=np.interp(E,G,y)
    for m,p in [("pca_source_basis",pp),("rbf",rb)]:rows.append(dict(seed=s,depth=depth,sequence="->".join(seq),method=m,nmse=float(np.mean((truth-p)**2)/(np.var(truth)+1e-12))))
 os.makedirs("origin_results",exist_ok=True)
 with open("origin_results/sfs023.csv","w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary={}
 for d in (2,3,4,5):
  summary[str(d)]={m:float(np.median([r["nmse"] for r in rows if r["depth"]==d and r["method"]==m])) for m in ("pca_source_basis","rbf")}
 out={"experiment":"SFS-023","seeds":32,"sequences_per_depth_per_seed":8,"depths":[2,3,4,5],"summary_median_nmse":summary,"seconds":round(time.time()-t,2),"claim_limit":"synthetic random-composition test; operator primitives remain shared"}
 with open("origin_results/sfs023_summary.json","w") as f:json.dump(out,f,indent=2)
 print(json.dumps(out,indent=2))
if __name__=="__main__":main()
