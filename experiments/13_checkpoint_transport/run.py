import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import itertools,time,json,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import rotate
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from transport import *
P=Path(__file__).resolve().parent
ANGLES=(-60,0,60,-30,30,90);ANCHORS=(-60,0,60);TEST=(-30,30,90);SEEDS=(1201,1207,1213,1217)
PAIRS=list(itertools.combinations(range(5),2));HOM=list(itertools.combinations(range(5,10),2));WAV=list(itertools.combinations(range(5),2))
def warp(x,a):return rotate(x.reshape(-1,8,8),a,axes=(1,2),reshape=False,order=1,mode='constant',cval=0,prefilter=False).reshape(-1,64)
def pair_data(x,y,p,r):
 ids=[r.choice(np.flatnonzero(y==c),80,replace=False) for c in p];return x[np.r_[ids[0],ids[1]]],np.r_[np.full(80,-1.),np.ones(80)]
def waves(seed):
 r=np.random.default_rng(seed);t=np.linspace(0,1,64);x=[];y=[]
 for c in range(5):
  for _ in range(160):
   freq=(c+1)*.8;phase=r.uniform(-.8,.8);am=r.uniform(.65,1.1);v=am*np.sin(2*np.pi*freq*t+phase)+.25*np.cos(2*np.pi*(freq+1)*t+r.uniform(-1,1))+r.normal(0,.12,len(t));x.append(np.clip(.5+.32*v,0,1));y.append(c)
 return np.array(x),np.array(y)
def bounds(a):return (-60,0,(a+60)/60) if a<0 else (0,60,a/60)
def prepare(seed,hidden):
 r=np.random.default_rng(seed+hidden);d=load_digits();x=d.data/16.;y=d.target;tr,te=train_test_split(np.arange(len(y)),test_size=.30,random_state=seed,stratify=y);W=r.normal(0,1/4,(64,hidden));b=r.uniform(-.5,.5,hidden);wx,wy=waves(seed+100)
 zoo={};start=time.perf_counter();target_ref={};queries={};source_examples=0
 for family,ps,xx,yy in [('target',PAIRS,x[tr],y[tr]),('hom',HOM,x[tr],y[tr]),('wave',WAV,wx,wy)]:
  for i,p in enumerate(ps):
   a,l=pair_data(xx,yy,p,np.random.default_rng([seed,i,{'target':1,'hom':2,'wave':3}[family]]));source_examples+=len(a)
   for angle in ANGLES:
    z=features(warp(a,angle),W,b);v=fit_head(z,l)
    if family=='target' and angle in TEST:target_ref[i,angle]=v
    else:zoo[family,i,angle]=v
   if family=='target':
    ids=te[np.isin(y[te],p)];lq=np.where(y[ids]==p[1],1.,-1.)
    for angle in TEST:queries[i,angle]=(warp(x[ids],angle),lq)
 # generation takes checkpoint arrays only; conventional reference kept separate.
 return zoo,target_ref,queries,W,b,time.perf_counter()-start

def construct(zoo,angle,hidden,seed):
 lo,hi,t=bounds(angle);Q=np.stack([interpolation(zoo['target',i,lo],zoo['target',i,hi],t) for i in range(10)])
 nearest=np.stack([zoo['target',i,lo if t<=.5 else hi] for i in range(10)]);outputs={'interpolation':Q,'nearest':nearest}
 hom=[('hom',i) for i in range(10)];wave=[('wave',i) for i in range(10)];mix=hom[:5]+wave[:5]
 for name,bank in [('homogeneous',hom),('heterogeneous',mix),('wave_only',wave)]:
  A=np.stack([interpolation(zoo[f,i,lo],zoo[f,i,hi],t) for f,i in bank]);R=np.stack([zoo[f,i,angle] for f,i in bank])-A
  outputs[name]=Q+transport(A,R,Q)
  if name=='heterogeneous':
   r=np.random.default_rng([seed,hidden,angle+90]);perm=np.r_[r.permutation(5),5+r.permutation(5)];outputs['shuffled']=Q+transport(A,R[perm],Q)
   ar=r.normal(size=A.shape);ar*=np.linalg.norm(A,axis=1,keepdims=True)/np.maximum(np.linalg.norm(ar,axis=1,keepdims=True),1e-12);rr=r.normal(size=R.shape);rr*=np.linalg.norm(R,axis=1,keepdims=True)/np.maximum(np.linalg.norm(rr,axis=1,keepdims=True),1e-12);outputs['random']=Q+transport(ar,rr,Q)
 return outputs

def score(y,p):return .5*(np.mean(p[y>0]>0)+np.mean(p[y<0]<=0)),float(np.mean((y-p)**2)/y.var())
def main():
 rows=[];timing=[];exports=[];start=time.perf_counter()
 for seed in SEEDS:
  for hidden in (0,64):
   zoo,ref,queries,W,b,prep=prepare(seed,hidden)
   for angle in TEST:
    t=time.perf_counter();o=construct(zoo,angle,hidden,seed);ms=(time.perf_counter()-t)*1000
    timing.append(dict(seed=seed,hidden=hidden,angle=angle,source_and_reference_seconds=prep,all_construction_ms=ms))
    for i,pair in enumerate(PAIRS):
     x,y=queries[i,angle];z=features(x,W,b)
     predictions={k:z@v[i] for k,v in o.items()};predictions['conventional']=z@ref[i,angle];predictions['inverse_warp']=features(warp(x,-angle),W,b)@zoo['target',i,0]
     for k,p in predictions.items():
      acc,err=score(y,p);rows.append(dict(seed=seed,hidden=hidden,pair='-'.join(map(str,pair)),angle=angle,method=k,balanced_accuracy=acc,nmse=err,n=len(y)))
     if seed==1201 and i==0 and angle==30:
      file=P/f'export_{hidden}.npz';np.savez_compressed(file,W=W,b=b,coef=o['heterogeneous'][i]);probe=P/f'probe_{hidden}.npz';np.savez_compressed(probe,x=x,y=y,pred=predictions['heterogeneous']);exports.append(dict(hidden=hidden,model=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),parameters=W.size+b.size+len(o['heterogeneous'][i]),accuracy=score(y,predictions['heterogeneous'])[0]))
   print('finished',seed,hidden,flush=True)
 with (P/'results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 # Mathematical stress test: random independent operators and rank-restricted auxiliary task spans.
 r=np.random.default_rng(90);positive=[]
 for rank in (2,4,8,16,32):
  for trial in range(20):
   A=r.normal(size=(rank,32));T=r.normal(size=(32,32));Q=r.normal(size=(64,32));Qspan=r.normal(size=(64,rank))@A;R=A@T
   for name,q in [('arbitrary',Q),('in_span',Qspan)]:
    p=transport(A,R,q,1e-10);positive.append(dict(rank=rank,trial=trial,query=name,relative_mse=float(np.mean((p-q@T)**2)/np.mean((q@T)**2))))
 (P/'theory.json').write_text(json.dumps(positive,indent=2));(P/'metadata.json').write_text(json.dumps(dict(timing=timing,exports=exports,runtime_seconds=time.perf_counter()-start,versions={'numpy':np.__version__}),indent=2));print('rows',len(rows),'seconds',time.perf_counter()-start)
if __name__=='__main__':main()
