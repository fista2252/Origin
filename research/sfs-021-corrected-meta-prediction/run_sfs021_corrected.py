#!/usr/bin/env python3
"""SFS-021 corrected: predict held-out MLP weights from support examples using donor-only meta-learning.
Held-out weights are NEVER read for prediction. Target support labels are allowed and explicitly reported.
"""
import os,csv,json,time
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.exceptions import ConvergenceWarning
import warnings
X=np.linspace(-1,1,96)[:,None]; XE=np.linspace(-1,1,401)[:,None]
def task(seed,x):
 r=np.random.default_rng(seed); pars=[(int(r.integers(4)),r.uniform(.8,3.5),r.uniform(-.8,.8),r.uniform(-np.pi,np.pi)) for _ in range(3)]; w=r.normal(size=3); nl=r.random()<.5
 def f(z):
  ts=[]
  for k,a,b,p in pars:
   q=z[:,0]
   ts.append([np.sin(a*np.pi*q+p),np.tanh(a*(q-b)),np.exp(-a*(q-b)**2),np.abs(q-b)][k])
  y=sum(a*b for a,b in zip(w,ts))
  return np.tanh(.9*y+.3*ts[0]*ts[1]) if nl else y
 # Fix normalization from the common training grid so support and evaluation targets share units.
 yref=f(X); mu,sd=yref.mean(),yref.std()+1e-8
 return (f(x)-mu)/sd
def flat(m): return np.concatenate([a.ravel() for a in m.coefs_]+[a.ravel() for a in m.intercepts_])
def assign(m,v):
 p=0
 for a in m.coefs_:
  n=a.size;a[:]=v[p:p+n].reshape(a.shape);p+=n
 for a in m.intercepts_:
  n=a.size;a[:]=v[p:p+n].reshape(a.shape);p+=n
 assert p==len(v)
def nmse(y,p): return float(np.mean((y-p)**2)/(np.var(y)+1e-12))
def main():
 t=time.time(); rows=[]; warnings.filterwarnings("ignore",category=ConvergenceWarning)
 for seed in range(24):
  tasks=[task(100000+seed*101+i,X) for i in range(8)]
  models=[]
  for y in tasks:
   m=MLPRegressor(hidden_layer_sizes=(32,16),activation="tanh",solver="lbfgs",alpha=1e-4,max_iter=500,random_state=777).fit(X,y);models.append(m)
  W=np.asarray([flat(m) for m in models]); held=seed%8; donors=[i for i in range(8) if i!=held]
  # Meta-training: donor support observations -> donor PCA coordinates. No held-out weights enter either fit.
  pca=PCA(n_components=3,svd_solver="full").fit(W[donors])
  Z=pca.transform(W[donors])
  # fixed, sparse support locations; target labels are the only task-specific input
  sx=np.linspace(-1,1,24)[:,None]; features=np.asarray([task(100000+seed*101+i,sx) for i in donors])
  target_y=task(100000+seed*101+held,sx)
  # Predict latent donor coordinates from the donor support functions
  meta=Ridge(alpha=1.0).fit(features,Z)
  zhat=meta.predict(target_y[None,:]); what=pca.inverse_transform(zhat)[0]
  template=MLPRegressor(hidden_layer_sizes=(32,16),activation="tanh",solver="lbfgs",max_iter=1,random_state=777).fit(X,tasks[donors[0]])
  assign(template,what)
  truth=task(100000+seed*101+held,XE); pred=template.predict(XE)
  rows.append(dict(seed=seed,method="donor_meta_prediction",function_nmse=nmse(truth,pred),support_points=24,donors=7))
  # honest baselines
  ens=np.mean([m.predict(XE) for m in models if m is not models[held]],axis=0)
  rows.append(dict(seed=seed,method="donor_output_ensemble",function_nmse=nmse(truth,ens),support_points=24,donors=7))
 os.makedirs("origin_results",exist_ok=True)
 with open("origin_results/sfs021_corrected.csv","w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary={m:float(np.median([r["function_nmse"] for r in rows if r["method"]==m])) for m in sorted(set(r["method"] for r in rows))}
 out={"experiment":"SFS-021-corrected","seeds":24,"summary_median_function_nmse":summary,"prediction_access":"held-out weights are not used; 24 target support labels are used for task conditioning","caveat":"small same-architecture synthetic meta-learning pilot","seconds":round(time.time()-t,2)}
 with open("origin_results/sfs021_corrected_summary.json","w") as f:json.dump(out,f,indent=2)
 print(json.dumps(out,indent=2))
if __name__=="__main__":main()
