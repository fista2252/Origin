#!/usr/bin/env python3
"""SFS-021: functional reconstruction of held-out neural-network donor weights.

Eight same-architecture MLP regressors learn independently sampled synthetic
functions. Shared initialization fixes neuron coordinates. PCA is fitted only
on seven donor weight vectors; reconstructed weights are evaluated on a dense
grid against weight-mean and donor-output-ensemble baselines.
"""
from __future__ import annotations
import csv,json,os,time,warnings
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
X=np.linspace(-1.,1.,128)[:,None]; XE=np.linspace(-1.,1.,501)[:,None]
def flatten(m): return np.concatenate([a.ravel() for a in m.coefs_]+[a.ravel() for a in m.intercepts_])
def assign(m,v):
    pos=0
    for a in m.coefs_:
        n=a.size; a[:]=v[pos:pos+n].reshape(a.shape); pos+=n
    for a in m.intercepts_:
        n=a.size; a[:]=v[pos:pos+n].reshape(a.shape); pos+=n
    if pos!=len(v): raise ValueError("weight vector length mismatch")
def nmse(y,p): return float(np.mean((y-p)**2)/(np.var(y)+1e-12))
def task_pair(seed):
    r=np.random.default_rng(seed); params=[]
    for _ in range(3): params.append((int(r.integers(0,4)),r.uniform(.8,3.5),r.uniform(-.8,.8),r.uniform(-np.pi,np.pi)))
    w=r.normal(size=3); nonlinear=r.random()<.5
    def f(x):
        terms=[]
        for k,a,b,phase in params:
            if k==0: z=np.sin(a*np.pi*x[:,0]+phase)
            elif k==1: z=np.tanh(a*(x[:,0]-b))
            elif k==2: z=np.exp(-a*(x[:,0]-b)**2)
            else: z=np.abs(x[:,0]-b)
            terms.append(z)
        y=sum(a*b for a,b in zip(w,terms))
        return np.tanh(.9*y+.3*terms[0]*terms[1]) if nonlinear else y
    raw=f(X); mu,sd=raw.mean(),raw.std()+1e-8
    return (raw-mu)/sd,(f(XE)-mu)/sd
def run(seed):
    pairs=[task_pair(900001+seed*101+i) for i in range(8)]
    models=[]; warnings.simplefilter("ignore",ConvergenceWarning)
    for y,_ in pairs:
        m=MLPRegressor(hidden_layer_sizes=(32,16),activation="tanh",solver="lbfgs",alpha=1e-4,max_iter=350,tol=1e-6,random_state=777)
        m.fit(X,y); models.append(m)
    W=np.asarray([flatten(m) for m in models]); held=seed%8
    donors=[i for i in range(8) if i!=held]; DW=W[donors]; truth=pairs[held][1]; mean_w=DW.mean(axis=0)
    out=[]
    for k in (1,2,3,5):
        p=PCA(n_components=k,svd_solver="full").fit(DW)
        recon=p.inverse_transform(p.transform(W[held][None,:]))[0]
        m=MLPRegressor(hidden_layer_sizes=(32,16),activation="tanh",solver="lbfgs",alpha=1e-4,max_iter=1,random_state=777)
        m.fit(X,pairs[held][0]); assign(m,recon); pred=m.predict(XE)
        out.append(dict(seed=seed,heldout_task=held,method="pca_weight_reconstruction",components=k,weight_nmse=nmse(W[held],recon),function_nmse=nmse(truth,pred)))
    mm=MLPRegressor(hidden_layer_sizes=(32,16),activation="tanh",solver="lbfgs",alpha=1e-4,max_iter=1,random_state=777)
    mm.fit(X,pairs[held][0]); assign(mm,mean_w)
    out.append(dict(seed=seed,heldout_task=held,method="donor_mean_weights",components=0,weight_nmse=nmse(W[held],mean_w),function_nmse=nmse(truth,mm.predict(XE))))
    ensemble=np.mean([models[i].predict(XE) for i in donors],axis=0)
    out.append(dict(seed=seed,heldout_task=held,method="donor_output_ensemble",components=0,weight_nmse=float("nan"),function_nmse=nmse(truth,ensemble)))
    return out
def main():
    t=time.time(); rows=[r for s in range(24) for r in run(s)]
    os.makedirs("origin_results",exist_ok=True)
    with open("origin_results/sfs021.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary={}
    for m in sorted({r["method"] for r in rows}):
        vals=[r["function_nmse"] for r in rows if r["method"]==m]
        summary[m]={"median_function_nmse":float(np.median(vals)),"n":len(vals)}
        if m!="donor_output_ensemble": summary[m]["median_weight_nmse"]=float(np.median([r["weight_nmse"] for r in rows if r["method"]==m]))
    out={"experiment":"SFS-021","seeds":24,"donor_tasks_per_seed":8,"architecture":[1,32,16,1],"shared_initialization_seed":777,"summary":summary,"seconds":round(time.time()-t,2),"claim_limit":"same-architecture synthetic MLP pilot only; no arbitrary cross-architecture weight synthesis claim"}
    with open("origin_results/sfs021_summary.json","w") as f: json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2))
if __name__=="__main__": main()
