#!/usr/bin/env python3
"""SFS-025: ablate source-basis structure against random and shuffled bases."""
import os,csv,json,time
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
G=np.linspace(-1,1,241);E=np.linspace(-1,1,601)
def norm(y):return (y-y.mean())/(y.std()+1e-8)
def main():
 t=time.time();rows=[]
 for s in range(48):
  r=np.random.default_rng(23000+s)
  def f(x):
   a,b,p=r.uniform(.8,4),r.uniform(-.7,.7),r.uniform(-np.pi,np.pi)
   ps=[np.sin(a*np.pi*x+p),np.tanh((a+1)*(x-b)),np.exp(-a*(x-b)**2),np.abs(x-b)]
   w=r.normal(size=4);return norm(sum(q*z for q,z in zip(w,ps)))
  S=np.asarray([f(G) for _ in range(180)]); y=f(G);ix=np.sort(r.choice(len(G),36,replace=False));obs=y[ix]+r.normal(0,.02,len(ix))
  pc=PCA(n_components=16,svd_solver="full").fit(S).components_
  rand=np.linalg.qr(r.normal(size=(16,len(G))).T)[0].T
  shuffled=pc.copy()
  for row in shuffled:r.shuffle(row)
  bases={"learned_pca":pc,"random_orthogonal":rand,"coordinate_shuffled_pca":shuffled}
  truth=np.interp(E,G,y)
  for name,B in bases.items():
   c=np.linalg.lstsq(B[:,ix].T,obs,rcond=1e-7)[0];pred=np.asarray([np.interp(E,G,b) for b in B]).T@c
   rows.append(dict(seed=s,method=name,nmse=float(np.mean((truth-pred)**2)/(np.var(truth)+1e-12))))
  rb=KernelRidge(alpha=.01,kernel="rbf",gamma=2).fit(G[ix,None],obs).predict(E[:,None])
  rows.append(dict(seed=s,method="rbf",nmse=float(np.mean((truth-rb)**2)/(np.var(truth)+1e-12))))
 os.makedirs("origin_results",exist_ok=True)
 with open("origin_results/sfs025.csv","w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary={m:float(np.median([r["nmse"] for r in rows if r["method"]==m])) for m in sorted(set(r["method"] for r in rows))}
 out={"experiment":"SFS-025","seeds":48,"summary_median_nmse":summary,"seconds":round(time.time()-t,2),"claim_limit":"tests whether learned source basis beats random/shuffled bases on this synthetic task"}
 with open("origin_results/sfs025_summary.json","w") as f:json.dump(out,f,indent=2)
 print(json.dumps(out,indent=2))
if __name__=="__main__":main()
