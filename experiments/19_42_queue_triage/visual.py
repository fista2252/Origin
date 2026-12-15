import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,csv
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.special import softmax
from networks import init,train
from core import forward
from transfer import ridge,kernel
from pathlib import Path
P=Path(__file__).parent

def main():
 d=load_digits();x=d.data/16.;y=d.target;rows=[]
 for seed in (6501,6507,6513):
  r=np.random.default_rng(seed);s,rest=train_test_split(np.arange(len(y)),test_size=.5,random_state=seed,stratify=y);sup,q=train_test_split(rest,test_size=.6,random_state=seed+1,stratify=y[rest]);
  def build(ids,source=False):
   xs=[];atts=[]
   for parity in (0,1):
    ii=ids[y[ids]%2==parity];base=x[ii]
    for rot in (0,1):
     if source and parity and rot:continue
     a=np.rot90(base.reshape(-1,8,8),axes=(1,2)).reshape(-1,64) if rot else base
     xs.append(a);atts.append(np.tile([parity,rot],(len(a),1)))
   return np.concatenate(xs),np.concatenate(atts)
  a,at=build(s,True);b,bt=build(sup);t,tt=build(q);truth=tt.prod(1);models=[];random=[]
  for j in range(2):
   m=init(64,32,2,r);random.append(m);models.append(train(a,np.eye(2)[at[:,j]],m,240,r,cls=True))
  def feat(x,bank):return np.c_[np.ones(len(x)),*[np.maximum(x@m[0]+m[1],0) for m in bank]]
  def row(method,shot,p):
   pred=p>=.5;rows.append(dict(exp=33,seed=seed,method=method,shots=shot,balanced_accuracy=float((np.mean(pred[truth==1])+np.mean(~pred[truth==0]))/2),accuracy=float(np.mean(pred==truth)),brier=float(np.mean((p-truth)**2))))
  p=softmax(forward(t,models[0]),axis=1)[:,1]*softmax(forward(t,models[1]),axis=1)[:,1];row('zero_shot_product',0,p)
  for shot in (5,20):
   ids=np.concatenate([r.choice(np.flatnonzero((bt[:,0]==p)&(bt[:,1]==z)),shot,False) for p in (0,1) for z in (0,1)]);xx=b[ids];yy=bt[ids].prod(1)
   # same support and fixed threshold for each control
   for name,bank in [('learned_ridge',models),('random_ridge',random)]:p=feat(t,bank)@ridge(feat(xx,bank),yy[:,None],.01);row(name,shot,np.clip(p.ravel(),0,1))
   p=kernel(xx,yy[:,None],t);row('raw_rbf',shot,np.clip(p.ravel(),0,1));m=train(xx,np.eye(2)[yy],init(64,32,2,r),240,r,cls=True);row('scratch',shot,softmax(forward(t,m),axis=1)[:,1])
 with (P/'visual.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
