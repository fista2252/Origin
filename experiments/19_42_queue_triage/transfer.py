import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,csv,time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.special import logsumexp
from core import forward,canon,expand
from networks import init,train,align
from pathlib import Path
P=Path(__file__).parent

def ridge(z,y,l=.1):return np.linalg.solve(z.T@z+l*len(z)*np.eye(z.shape[1]),z.T@y)
def feat(x,m):return np.c_[np.ones(len(x)),np.maximum(x@m[0]+m[1],0)]
def kernel(x,y,q):
 d=((x[:,None]-x[None])**2).sum(2);dq=((q[:,None]-x[None])**2).sum(2);scale=max(np.median(d[d>0]),1e-9);return np.exp(-dq/scale)@np.linalg.solve(np.exp(-d/scale)+.01*np.eye(len(x)),y)
def main():
 d=load_digits();x=d.data/16.;y=d.target;rows=[]
 for seed in (6201,6207,6213):
  r=np.random.default_rng(seed);tr,te=train_test_split(np.arange(len(x)),test_size=.3,random_state=seed,stratify=y);s=tr[y[tr]<5];sq=te[y[te]<5];t=tr[y[tr]>=5];tq=te[y[te]>=5];X,Y=x[s],np.eye(5)[y[s]];Xq,Yq=x[tq],y[tq]-5;source=[]
  for h in (24,40):
   m=init(64,h,5,r);a=train(X,Y,m,240,r,cls=True);source.append((m,a));
  def row(exp,method,shot,p,truth,ms=0,extra=0):
   rows.append(dict(exp=exp,seed=seed,method=method,shots=shot,accuracy=float(np.mean(p.argmax(1)==truth)),loss=float(np.mean(logsumexp(p,axis=1)-p[np.arange(len(p)),truth])),ms=ms,extra=extra))
  for shot in (5,20):
   ids=np.concatenate([r.choice(t[y[t]==j],shot,False) for j in range(5,10)]);xs=x[ids];ys=np.eye(5)[y[ids]-5];m,a=source[0]
   for name,net in [('learned',a),('random',m)]:
    start=time.perf_counter();z=feat(xs,net);w=ridge(z,ys);p=feat(Xq,net)@w;row(23,name,shot,p,Yq,(time.perf_counter()-start)*1e3);row(24,name,shot,p,Yq)
   start=time.perf_counter();p=kernel(xs,ys,Xq);row(23,'raw_rbf',shot,p,Yq,(time.perf_counter()-start)*1e3);row(24,'raw_rbf',shot,p,Yq)
   mnew=init(64,24,5,r);start=time.perf_counter();mnew=train(xs,ys,mnew,180,r,cls=True);row(24,'scratch',shot,forward(Xq,mnew),Yq,(time.perf_counter()-start)*1e3)
   mnew=(a[0],a[1],mnew[2]*0,mnew[3]*0);start=time.perf_counter();mnew=train(xs,ys,mnew,180,r,cls=True);row(24,'finetune',shot,forward(Xq,mnew),Yq,(time.perf_counter()-start)*1e3)
  # Exact function-preserving width expansion, not novel capability.
  a=source[0][1];b=source[1][1];ref=forward(x[sq],a);m=expand(a,40);row(25,'exact_split',0,forward(x[sq],m),y[sq],extra=float(np.max(abs(ref-forward(x[sq],m)))));z=(np.pad(a[0],((0,0),(0,16))),np.pad(a[1],(0,16)),np.pad(a[2],((0,16),(0,0))),a[3]);row(25,'zero_padding',0,forward(x[sq],z),y[sq],extra=float(np.max(abs(ref-forward(x[sq],z)))));z=(np.c_[a[0],r.normal(size=(64,16))*.1],np.r_[a[1],np.zeros(16)],np.r_[a[2],r.normal(size=(16,5))*.1],a[3]);row(25,'random_expansion',0,forward(x[sq],z),y[sq]);row(25,'trained_width40',0,forward(x[sq],b),y[sq])
  b=train(X,Y,init(64,24,5,r),240,r,cls=True)
  for kind in ('unaligned','canonical_sort','weight_matching','activation_matching','random_permutation'):
   if kind=='unaligned':aa,bb=a,b
   elif kind=='canonical_sort':aa,bb=canon(a),canon(b)
   elif kind=='weight_matching':aa,bb=align(a,b)
   elif kind=='activation_matching':aa,bb=align(a,b,X)
   else:
    aa,bb=canon(a),canon(b);perm=r.permutation(24);bb=(bb[0][:,perm],bb[1][perm],bb[2][perm],bb[3])
   m=tuple((u+v)/2 for u,v in zip(aa,bb));row(26,kind,0,forward(x[sq],m),y[sq])
  row(26,'source_ensemble',0,(forward(x[sq],a)+forward(x[sq],b))/2,y[sq]);print(seed,flush=True)
 with (P/'transfer.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
