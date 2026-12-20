#!/usr/bin/env python3
"""SFS-022: transfer across disjoint source and target function families."""
import os,csv,json,time
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
G=np.linspace(-1,1,241);E=np.linspace(-1,1,601)
def norm(y):return (y-y.mean())/(y.std()+1e-8)
def source_fn(r,x):
 k=int(r.integers(4));a=r.uniform(.8,4);b=r.uniform(-.8,.8);p=r.uniform(-np.pi,np.pi)
 return norm([np.sin(a*np.pi*x+p),np.tanh(a*(x-b)),np.exp(-a*(x-b)**2),np.abs(x-b)][k])
def target_fn(r,x):
 # Deliberately disjoint target family: polynomial, rational, sawtooth-like and chirp functions.
 k=int(r.integers(4));a=r.uniform(.5,2.5);b=r.uniform(-.7,.7);p=r.uniform(-np.pi,np.pi)
 if k==0:y=(x-b)**3+a*(x-b)**2
 elif k==1:y=(x-b)/(1+a*(x-b)**2)
 elif k==2:y=2*((a*x+p/np.pi)%1)-1
 else:y=np.sin((a+2*x*x)*np.pi*x+p)
 return norm(y)
def nmse(y,p):return float(np.mean((y-p)**2)/(np.var(y)+1e-12))
def main():
 t=time.time();rows=[]
 for s in range(32):
  sr=np.random.default_rng(7000+s);tr=np.random.default_rng(9000+s)
  S=np.asarray([source_fn(sr,G) for _ in range(200)]); y=target_fn(tr,G)
  ix=np.sort(tr.choice(len(G),36,replace=False));obs=y[ix]+tr.normal(0,.02,len(ix))
  B=PCA(n_components=16,svd_solver="full").fit(S).components_;c=np.linalg.lstsq(B[:,ix].T,obs,rcond=1e-7)[0]
  pred=np.asarray([np.interp(E,G,b) for b in B]).T@c
  rbf=KernelRidge(alpha=.01,kernel="rbf",gamma=2).fit(G[ix,None],obs).predict(E[:,None])
  poly=make_pipeline(PolynomialFeatures(5),Ridge(alpha=.01)).fit(G[ix,None],obs).predict(E[:,None])
  truth=np.interp(E,G,y)
  for m,p in [("pca_source_basis",pred),("rbf",rbf),("polynomial",poly)]:rows.append(dict(seed=s,method=m,nmse=nmse(truth,p)))
 os.makedirs("origin_results",exist_ok=True)
 with open("origin_results/sfs022.csv","w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary={m:float(np.median([r["nmse"] for r in rows if r["method"]==m])) for m in ("pca_source_basis","rbf","polynomial")}
 out={"experiment":"SFS-022","seeds":32,"source_family":"sin/tanh/Gaussian/absolute","target_family":"cubic/rational/sawtooth/chirp","summary_median_nmse":summary,"seconds":round(time.time()-t,2),"claim_limit":"tests transfer across disjoint function families; not neural atom discovery"}
 with open("origin_results/sfs022_summary.json","w") as f:json.dump(out,f,indent=2)
 print(json.dumps(out,indent=2))
if __name__=="__main__":main()
