"""Checkpoint-only Gram recovery on independently learned hidden feature maps."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import csv,time,json,hashlib
from pathlib import Path
import numpy as np
import torch
from sklearn.datasets import load_digits,load_breast_cancer,load_diabetes
from sklearn.model_selection import train_test_split
from tomography import recover,compile_head
P=Path(__file__).resolve().parent
SEEDS=(5701,5707,5713); WIDTH=32; COUNTS=(2,4,8,16,34); LAMS=(.03,.3)

def data(name,seed):
 d={'digits':load_digits,'cancer':load_breast_cancer,'diabetes':load_diabetes}[name]();x=d.data.astype(float);y=d.target;reg=name=='diabetes';a,b=train_test_split(np.arange(len(x)),test_size=.3,random_state=seed,stratify=None if reg else y)
 mu=x[a].mean(0);sd=np.maximum(x[a].std(0),1e-8);x=(x-mu)/sd
 if reg:y=((y-y[a].mean())/y[a].std())[:,None]
 else:y=np.eye(int(y.max())+1)[y]
 return x[a],y[a],x[b],y[b],reg,mu,sd

def train(x,y,reg,seed):
 torch.manual_seed(seed);xx=torch.tensor(x,dtype=torch.float32);yy=torch.tensor(y,dtype=torch.float32);h=torch.nn.Linear(x.shape[1],WIDTH);o=torch.nn.Linear(WIDTH,y.shape[1]);opt=torch.optim.Adam(list(h.parameters())+list(o.parameters()),lr=.01)
 for i in range(120):
  opt.zero_grad();p=o(torch.relu(h(xx)));loss=(p-yy).square().mean() if reg else torch.nn.functional.cross_entropy(p,yy.argmax(1));loss.backward();opt.step()
 return h.weight.detach().numpy().astype(float),h.bias.detach().numpy().astype(float)

def features(x,a,c,mu=None,sd=None):
 z=np.maximum(x@a.T+c,0)
 if mu is None:mu=z.mean(0);sd=np.maximum(z.std(0),1e-4)
 return np.c_[(z-mu)/sd,np.ones(len(x))],mu,sd

def metric(y,p,reg):
 if reg:return float(np.mean((y-p)**2)/np.var(y))
 lab=y.argmax(1);return float(np.mean([np.mean(p[lab==k].argmax(1)==k) for k in np.unique(lab)]))

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];timing=[];exports=[]
 for name in ('digits','cancer','diabetes'):
  for seed in SEEDS:
   x,y,xq,yq,reg,xmu,xsd=data(name,seed);t=time.perf_counter();a,c=train(x,y,reg,seed);z,mu,sd=features(x,a,c);zq,_,_=features(xq,a,c,mu,sd);g=z.T@z/len(z);b=z.T@y/len(z);d=len(g);prep=time.perf_counter()-t;r=np.random.default_rng(seed);perm=r.permutation(WIDTH);subsets=[np.r_[perm[:n],WIDTH] for n in (8,16,24)]
   plans={'isotropic':np.vstack([np.full(d,.1),np.repeat(np.geomspace(.003,3,33)[:,None],d,axis=1)]),'diagonal':np.vstack([np.full(d,.1),np.exp(r.uniform(np.log(.003),np.log(3),(33,d)))])}
   for family,ds in plans.items():
    t=time.perf_counter();w=np.stack([np.linalg.solve(g+np.diag(v),b) for v in ds]);source_ms=(time.perf_counter()-t)*1000
    for count in COUNTS:
     for precision in ('float64','float32'):
      ww=w[:count].astype(precision);t=time.perf_counter();gh,bh,rank,cond=recover(ww,ds[:count],1e-10 if precision=='float64' else 1e-6);recovery_ms=(time.perf_counter()-t)*1000
      gram_error=float(np.linalg.norm(gh-g)/max(np.linalg.norm(g),1e-12));timing.append(dict(dataset=name,seed=seed,family=family,count=count,precision=precision,rank=rank,condition_number=cond,gram_rel_error=gram_error,recovery_ms=recovery_ms,source_34_heads_ms=source_ms,feature_train_seconds=prep))
      for ids in subsets:
       for lam in LAMS:
        ref=compile_head(g,b,ids,lam);refp=zq[:,ids]@ref;t=time.perf_counter();new=compile_head(gh,bh,ids,lam);build_ms=(time.perf_counter()-t)*1000;pred=zq[:,ids]@new;base=zq[:,ids]@w[0,ids];err=lambda p:float(np.mean((p-refp)**2)/max(np.mean(refp**2),1e-12))
        rows.append(dict(dataset=name,seed=seed,family=family,count=count,precision=precision,units=len(ids)-1,lam=lam,rank=rank,gram_rel_error=gram_error,relative_prediction_mse=err(pred),masked_anchor_mse=err(base),score=metric(yq,pred,reg),anchor_score=metric(yq,base,reg),reference_score=metric(yq,refp,reg),build_ms=build_ms))
        if family=='diagonal' and count==34 and precision=='float64' and len(ids)==17 and lam==.03 and seed==SEEDS[0]:
         file=P/f'export_{name}.npz';np.savez_compressed(file,a=a[ids[:-1]],c=c[ids[:-1]],mu=mu[ids[:-1]],sd=sd[ids[:-1]],xmu=xmu,xsd=xsd,w=new);np.savez_compressed(P/f'probe_{name}.npz',x=xq*xsd+xmu,pred=pred,ref=refp);exports.append(dict(dataset=name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),rank=rank,relative_prediction_mse=err(pred)))
   print(name,seed,'complete',flush=True)
 with (P/'results.csv').open('w',newline='') as f:wri=csv.DictWriter(f,fieldnames=rows[0]);wri.writeheader();wri.writerows(rows)
 with (P/'recovery.csv').open('w',newline='') as f:wri=csv.DictWriter(f,fieldnames=timing[0]);wri.writeheader();wri.writerows(timing)
 (P/'exports.json').write_text(json.dumps(exports,indent=2)+'\n')
if __name__=='__main__':main()
