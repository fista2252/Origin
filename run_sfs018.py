#!/usr/bin/env python3
"""SFS-018: test low-dimensional reconstruction of aligned neural network weights."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import csv,json,time,copy
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

def flatten(model): return np.concatenate([x.ravel() for x in model.coefs_]+[x.ravel() for x in model.intercepts_])
def assign(model,v):
 pos=0
 for a in model.coefs_:
  n=a.size; a[:]=v[pos:pos+n].reshape(a.shape); pos+=n
 for a in model.intercepts_:
  n=a.size; a[:]=v[pos:pos+n].reshape(a.shape); pos+=n
def run(seed):
 data=load_digits(); X=data.data/16.0; y=data.target
 # Ten related tasks: binary one-vs-rest classifiers, same architecture and deterministic shared initialization.
 Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=seed,stratify=y)
 donors=[]
 for digit in range(10):
  model=MLPClassifier(hidden_layer_sizes=(48,24),activation="tanh",solver="adam",alpha=1e-3,
    max_iter=100,random_state=777,warm_start=False,early_stopping=False)
  model.fit(Xtr,(ytr==digit).astype(int)); donors.append(model)
 W=np.array([flatten(m) for m in donors])
 # Hold out one donor; learn a PCA subspace only from the other nine.
 held=seed%10; train=np.delete(W,held,axis=0); truth=W[held]
 mean=train.mean(axis=0); results=[]
 for k in (1,2,4,6):
  p=PCA(n_components=k).fit(train); recon=p.inverse_transform(p.transform(truth[None,:]))[0]
  model=copy.deepcopy(donors[held]); assign(model,recon)
  pred=model.predict(Xte); truth_y=(yte==held).astype(int)
  prob=model.predict_proba(Xte)[:,1]\n  results.append(dict(seed=seed,heldout_digit=held,method="pca",components=k,weight_nmse=float(np.mean((truth-recon)**2)/(np.var(truth)+1e-12)),accuracy=float(accuracy_score(truth_y,pred)),balanced_accuracy=float(balanced_accuracy_score(truth_y,pred)),roc_auc=float(roc_auc_score(truth_y,prob))))
 # Mean and random-subspace baselines.
 for name,recon in [("donor_mean",mean)]:
  model=copy.deepcopy(donors[held]); assign(model,recon)
  truth_y=(yte==held).astype(int); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
  results.append(dict(seed=seed,heldout_digit=held,method=name,components=0,weight_nmse=float(np.mean((truth-recon)**2)/(np.var(truth)+1e-12)),accuracy=float(accuracy_score(truth_y,pred)),balanced_accuracy=float(balanced_accuracy_score(truth_y,pred)),roc_auc=float(roc_auc_score(truth_y,prob))))
 return results
if __name__=="__main__":
 t=time.time(); rows=[]
 for s in range(30): rows.extend(run(s))
 os.makedirs("origin_results",exist_ok=True)
 with open("origin_results/sfs018.csv","w",newline="") as f:
  fields=sorted(set().union(*(row.keys() for row in rows)))\n  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
 summary={}
 for method in sorted(set(x["method"] for x in rows)):
  vals=[x["accuracy"] for x in rows if x["method"]==method]
  summary[method]={"median_accuracy":float(np.median(vals)),"median_balanced_accuracy":float(np.median([x["balanced_accuracy"] for x in rows if x["method"]==method])),"median_roc_auc":float(np.median([x["roc_auc"] for x in rows if x["method"]==method])),"n":len(vals)}
 open("origin_results/sfs018_summary.json","w").write(json.dumps({"experiment":"SFS-018","seeds":30,"donor_tasks":10,"architecture":[64,48,24,2],"summary":summary,"seconds":time.time()-t},indent=2))
 print(json.dumps(summary,indent=2))
