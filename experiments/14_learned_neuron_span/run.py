"""Frozen source-selection pilot on real digits and synthetic waveform auxiliaries."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import itertools,csv,time,json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from span import canonical,logits,pick,construct
ROOT=Path(__file__).resolve().parent
SEEDS=(4601,4607,4613,4619); WIDTH=24; K=4
METHODS=('anchor','hom_random','mixed_random','mixed_nearest','mixed_coverage','hom_all','mixed_all','mean_coverage','retrieve_coverage','shuffled_coverage','scratch','finetune')

def corrupt(x,kind):
 a=x.reshape(-1,8,8).copy()
 if kind=='mask':a[:,2:6,2:6]=0
 elif kind=='blur':a=gaussian_filter(a,sigma=(0,1.,1.),mode='nearest')
 else:raise ValueError(kind)
 return a.reshape(-1,64)

def fit(x,y,seed,steps,start=None):
 torch.manual_seed(seed); x=torch.tensor(x,dtype=torch.float32);y=torch.tensor(y,dtype=torch.float32);m,n,d=x.shape
 if start is None:
  a=torch.randn(m,d,WIDTH)*.12;b=torch.randn(m,1,WIDTH)*.05;v=torch.randn(m,WIDTH,1)*.15;c=torch.zeros(m,1,1)
 else:a,b,v,c=[t.clone() for t in start]
 params=[t.requires_grad_() for t in (a,b,v,c)];o=torch.optim.Adam(params,lr=.018 if start is None else .009)
 for step in range(steps):
  o.zero_grad();p=(torch.bmm(torch.relu(torch.bmm(x,a)+b),v)+c).squeeze(-1)
  loss=(torch.nn.functional.binary_cross_entropy_with_logits(p,y,reduction='none').mean(1)+.0005*(a.square().mean((1,2))+v.square().mean((1,2)))).sum();loss.backward();o.step()
 return [t.detach() for t in params]

def states(p):
 a,b,v,c=[t.numpy() for t in p]
 return [canonical(np.c_[a[i].T,b[i,0]],v[i,:,0],c[i,0,0]) for i in range(len(a))]

def waves(seed):
 r=np.random.default_rng(seed);t=np.linspace(0,1,64);xs=[];ys=[]
 for k in range(5):
  for _ in range(140):
   f=(k+1)*.75;v=np.sin(2*np.pi*f*t+r.uniform(-1,1))+.3*np.cos(2*np.pi*(f+.5)*t+r.uniform(-1,1))+r.normal(0,.18,64)
   xs.append(np.clip(.5+.32*v,0,1));ys.append(k)
 return np.asarray(xs),np.asarray(ys)

def dataset(seed):
 d=load_digits();x=d.data/16.;y=d.target;tr,te=train_test_split(np.arange(len(y)),test_size=.30,stratify=y,random_state=seed)
 r=np.random.default_rng(seed);classes=r.permutation(10);target=list(itertools.combinations(sorted(classes[:5]),2));hom=list(itertools.combinations(sorted(classes[5:]),2));wav=list(itertools.combinations(range(5),2));wx,wy=waves(seed+1);xs=[];ys=[];queries=[]
 for family,pairs,xx,yy in [('target',target,x[tr],y[tr]),('hom',hom,x[tr],y[tr]),('wave',wav,wx,wy)]:
  for a,b in pairs:
   ids=np.r_[r.choice(np.flatnonzero(yy==a),80,replace=False),r.choice(np.flatnonzero(yy==b),80,replace=False)]
   xs.append(xx[ids]);ys.append(np.r_[np.zeros(80),np.ones(80)])
   if family=='target':
    i=te[np.isin(y[te],[a,b])];queries.append((x[i],(y[i]==b).astype(float)))
 return np.array(xs),np.array(ys),queries,target

def score(p,y):
 return float(.5*(np.mean(p[y==0]<0)+np.mean(p[y==1]>=0))),float(np.mean(np.logaddexp(0,p)-y*p))

def main(seed):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);xs,ys,queries,pairs=dataset(seed);t=time.perf_counter();base=fit(xs,ys,seed,120);anchor=states(base);prep=time.perf_counter()-t;rows=[];info=[]
 for kind in ('mask','blur'):
  xx=corrupt(xs.reshape(-1,64),kind).reshape(xs.shape);t=time.perf_counter();adapt=fit(xx[10:],ys[10:],seed+10,70,[p[10:] for p in base]);bank=list(zip(anchor[10:],states(adapt)));adapt_s=time.perf_counter()-t;A=np.stack([v[0][0] for v in bank]);preds=[]
  # No reference or target corruption labels enter the construction loop.
  for i,(x,y) in enumerate(queries):
   x=corrupt(x,kind);q=anchor[i][0];r=np.random.default_rng([seed,i,0 if kind=='mask' else 1]);options={};times={};selected={}
   for meth in METHODS[:-2]:
    t=time.perf_counter()
    if meth=='anchor':s=anchor[i];ids=[]
    else:
     if meth=='hom_random':ids=pick(A[:10],q,K,'random',r)
     elif meth=='mixed_random':ids=pick(A,q,K,'random',r)
     elif meth=='mixed_nearest':ids=pick(A,q,K,'nearest',r)
     elif meth=='hom_all':ids=list(range(10))
     elif meth=='mixed_all':ids=list(range(20))
     else:ids=pick(A,q,K,'coverage',r)
     rule={'mean_coverage':'mean','retrieve_coverage':'retrieve','shuffled_coverage':'shuffle'}.get(meth,'linear');s=construct(anchor[i],bank,ids,rule,r)
    times[meth]=(time.perf_counter()-t)*1000;options[meth]=s;selected[meth]=ids
   preds.append((x,y,options,times,selected))
   if i==0 and kind=='mask':
    z,c=options['mixed_coverage'];np.savez_compressed(ROOT/f'export_{seed}.npz',z=z,c=c);np.savez_compressed(ROOT/f'probe_{seed}.npz',x=x,y=y,pred=logits(x,(z,c)))
  t=time.perf_counter();scratch=states(fit(xx[:10],ys[:10],seed+20,120));scratch_ms=(time.perf_counter()-t)*100
  t=time.perf_counter();fine=states(fit(xx[:10],ys[:10],seed+30,70,[p[:10] for p in base]));fine_ms=(time.perf_counter()-t)*100
  for i,(x,y,options,times,selected) in enumerate(preds):
   options.update(scratch=scratch[i],finetune=fine[i]);times.update(scratch=scratch_ms,finetune=fine_ms)
   for meth in METHODS:
    acc,loss=score(logits(x,options[meth]),y);ids=selected.get(meth,[]);rows.append(dict(seed=seed,condition=kind,pair='-'.join(map(str,pairs[i])),method=meth,balanced_accuracy=acc,logloss=loss,fit_ms=times[meth],selected='-'.join(map(str,ids)),wave_count=sum(j>=10 for j in ids)))
  info.append(dict(condition=kind,source_adapt_seconds=adapt_s,scratch_per_model_ms=scratch_ms,finetune_per_model_ms=fine_ms))
 with (ROOT/f'rows_{seed}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (ROOT/f'info_{seed}.json').write_text(json.dumps(dict(seed=seed,anchor_train_seconds=prep,conditions=info),indent=2)+'\n');print(seed,len(rows),'rows',flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
