#!/usr/bin/env python3
"""SFS-015: learn reusable 1-D function dictionaries from source tasks; test held-out tasks."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import csv,json,time,concurrent.futures
import numpy as np
from sklearn.decomposition import PCA, DictionaryLearning
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

X=np.linspace(-1,1,201); XE=np.linspace(-1,1,501)
def norm(y): return (y-y.mean())/(y.std()+1e-9)
def primitive(r,k):
 a=r.uniform(.7,9); b=r.uniform(-.9,.9); ph=r.uniform(-np.pi,np.pi)
 fs=[lambda:np.sin(a*np.pi*X+ph),lambda:np.cos(a*np.pi*X+ph),lambda:np.tanh(a*(X-b)),lambda:np.maximum(0,X-b),lambda:np.abs(X-b),lambda:np.exp(-a*(X-b)**2),lambda:1/(1+np.exp(-a*(X-b))),lambda:np.sign(np.sin(a*np.pi*X+ph))]
 return norm(fs[k%len(fs)]())
def task(r,allowed):
 ids=r.choice(allowed,size=4,replace=True); c=r.normal(size=4); c/=np.linalg.norm(c)+1e-9
 return norm(sum(w*primitive(r,int(i)) for w,i in zip(c,ids)))
def basis_models(S):
 out={}
 out["pca"]=PCA(n_components=12,random_state=0).fit(S).components_
 out["dictionary"]=DictionaryLearning(n_components=16,alpha=.7,max_iter=250,tol=1e-4,random_state=0,fit_algorithm="lars").fit(S).components_
 shifted=S-S.min()+1e-5
 from sklearn.decomposition import NMF
 out["nmf"]=NMF(n_components=12,init="nndsvda",max_iter=500,random_state=0).fit(shifted).components_
 r=np.random.default_rng(991); out["random"]=r.normal(size=(12,S.shape[1]))
 return out
def score_basis(B,ix,y):
 Bs=np.array([np.interp(X[ix],X,b) for b in B]).T
 Be=np.array([np.interp(XE,X,b) for b in B]).T
 coef=np.linalg.lstsq(Bs,y,rcond=1e-7)[0]
 return float(np.mean((np.interp(XE,X,target_global)-Be@coef)**2)/(np.var(np.interp(XE,X,target_global))+1e-12))
def run(seed):
 global target_global
 r=np.random.default_rng(seed); S=np.array([task(r,np.arange(8)) for _ in range(120)])
 # Held-out task parameters and mixtures; same primitive families, new instances.
 target_global=task(r,np.arange(8)); ix=np.sort(r.choice(len(X),24,replace=False)); y=target_global[ix]+r.normal(0,.02,len(ix))
 rows=[]
 for name,B in basis_models(S).items():
  Bs=np.array([np.interp(X[ix],X,b) for b in B]).T; Be=np.array([np.interp(XE,X,b) for b in B]).T
  pred=Be@np.linalg.lstsq(Bs,y,rcond=1e-7)[0]
  rows.append(dict(seed=seed,method=name,nmse=float(np.mean((np.interp(XE,X,target_global)-pred)**2)/(np.var(np.interp(XE,X,target_global))+1e-12))))
 for name,m in [("polynomial",make_pipeline(PolynomialFeatures(16),Ridge(alpha=1e-3))),("rbf",KernelRidge(alpha=1e-3,kernel="rbf",gamma=2.))]:
  m.fit(X[ix,None],y); pred=m.predict(XE[:,None]); rows.append(dict(seed=seed,method=name,nmse=float(np.mean((np.interp(XE,X,target_global)-pred)**2)/(np.var(np.interp(XE,X,target_global))+1e-12))))
 return rows
if __name__=="__main__":
 t=time.time()
 with concurrent.futures.ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 2)) as ex: groups=list(ex.map(run,range(30)))
 rows=[z for g in groups for z in g]
 os.makedirs("origin_results",exist_ok=True)
 with open("origin_results/sfs015.csv","w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
 summary={m:float(np.median([x["nmse"] for x in rows if x["method"]==m])) for m in sorted(set(x["method"] for x in rows))}
 open("origin_results/sfs015_summary.json","w").write(json.dumps({"experiment":"SFS-015","seeds":30,"source_tasks_per_seed":120,"medians":summary,"seconds":time.time()-t},indent=2))
 print(json.dumps(summary,indent=2))
