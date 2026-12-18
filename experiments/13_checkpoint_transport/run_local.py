import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import csv,time
from pathlib import Path
import numpy as np
import run
from local import geom_head,local_transport
from transport import transport
run.PAIRS,run.HOM=run.HOM,run.PAIRS
P=Path(__file__).resolve().parent
rows=[]
for seed in (2201,2207,2213,2217):
 zoo,ref,queries,W,b,prep=run.prepare(seed,0)
 for angle in run.TEST:
  Q=np.stack([geom_head(zoo['target',i,0],angle) for i in range(10)]);o={'geometry':Q}
  lo,hi,t=run.bounds(angle);o['interpolation']=np.stack([(1-t)*zoo['target',i,lo]+t*zoo['target',i,hi] for i in range(10)])
  hom=[('hom',i) for i in range(10)];wave=[('wave',i) for i in range(10)]
  for name,bank in [('hom',hom),('mix',hom[:5]+wave[:5]),('wave',wave)]:
   A=np.stack([geom_head(zoo[f,i,0],angle) for f,i in bank]);R=np.stack([zoo[f,i,angle] for f,i in bank])-A
   o['global_'+name]=Q+transport(A,R,Q);o['local_'+name]=Q+local_transport(A,R,Q)
   if name=='mix':
    r=np.random.default_rng([seed,angle+90]);p=np.r_[r.permutation(5),5+r.permutation(5)];o['local_shuffled']=Q+local_transport(A,R[p],Q)
    ar=r.normal(size=A.shape);ar*=np.linalg.norm(A,axis=1,keepdims=True)/np.linalg.norm(ar,axis=1,keepdims=True);rr=r.normal(size=R.shape);rr*=np.linalg.norm(R,axis=1,keepdims=True)/np.linalg.norm(rr,axis=1,keepdims=True);o['local_random']=Q+local_transport(ar,rr,Q)
  o['conventional']=np.stack([ref[i,angle] for i in range(10)])
  for i,pair in enumerate(run.PAIRS):
   x,y=queries[i,angle];z=np.column_stack([np.ones(len(x)),x])
   for k,v in o.items():
    acc,err=run.score(y,z@v[i]);rows.append(dict(seed=seed,pair='-'.join(map(str,pair)),angle=angle,method=k,balanced_accuracy=acc,nmse=err,n=len(y)))
 print('finished',seed,flush=True)
with (P/'local_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
