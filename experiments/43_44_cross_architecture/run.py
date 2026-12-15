import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import time,json,csv,sys,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from bridge import ridge,predict,transport,augmented
P=Path(__file__).resolve().parent
torch.set_num_threads(1)
class Net(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  self.body=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,40),nn.ReLU()) if kind=='mlp' else nn.Sequential(nn.Unflatten(1,(1,8,8)),nn.Conv2d(1,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(12,20,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(320,56),nn.ReLU())
  self.head=nn.Linear(40 if kind=='mlp' else 56,5)
 def forward(self,x):return self.head(self.body(x))
def fit(m,x,y,epochs,seed):
 g=torch.Generator().manual_seed(seed);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001);x=torch.tensor(x,dtype=torch.float32);y=torch.tensor(y,dtype=torch.long)
 for _ in range(epochs):
  for ix in torch.randperm(len(x),generator=g).split(64):
   opt.zero_grad();nn.functional.cross_entropy(m(x[ix]),y[ix]).backward();opt.step()
 return m.eval()
def feat(m,x):
 with torch.no_grad():return m.body(torch.tensor(x,dtype=torch.float32)).numpy().astype(float)
def logits(m,x):
 with torch.no_grad():return m(torch.tensor(x,dtype=torch.float32)).numpy()
def dist(a,b):return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)-2*a@b.T,0)
def kernel(a,y,q):
 d=dist(a,a);gamma=1/max(np.median(d[np.triu_indices(len(a),1)]),1e-8);k=np.exp(-gamma*d);ym=y.mean(0);alpha=np.linalg.solve(k+.01*len(a)*np.eye(len(a)),y-ym);return np.exp(-gamma*dist(q,a))@alpha+ym
class Export(nn.Module):
 def __init__(self,model,w):
  super().__init__();self.body=model.body;self.head=nn.Linear(w.shape[0]-1,w.shape[1]);self.head.weight.data.copy_(torch.tensor(w[1:].T,dtype=torch.float32));self.head.bias.data.copy_(torch.tensor(w[0],dtype=torch.float32))
 def forward(self,x):return self.head(self.body(x))
def run(seed):
 d=load_digits();x=d.data.astype(np.float32)/16;y=d.target;pool,query=train_test_split(np.arange(len(y)),test_size=.3,random_state=seed,stratify=y);old=pool[y[pool]<5];new=pool[y[pool]>=5];q=query[y[query]>=5];r=np.random.default_rng(seed);support=np.concatenate([r.choice(new[y[new]==c],20,replace=False) for c in range(5,10)]);remain=np.setdiff1d(new,support);ys=np.eye(5)[y[support]-5];models={};random={};rows=[];meta={}
 for i,k in enumerate(('mlp','cnn')):
  torch.manual_seed(seed+i);m=Net(k);random[k]=copy.deepcopy(m).eval();t=time.perf_counter();models[k]=fit(m,x[old],y[old],35,seed+i);meta[k]={'pretrain_s':time.perf_counter()-t,'old_acc':float(np.mean(logits(m,x[query[y[query]<5]]).argmax(1)==y[query[y[query]<5]]))}
 for donor,rec in (('cnn','mlp'),('mlp','cnn')):
  a,b=models[donor],models[rec];wd=ridge(feat(a,x[support]),ys);tq=predict(feat(a,x[q]),wd);bq=feat(b,x[q]);rq=feat(random[rec],x[q]);bs=feat(b,x[support]);direct=predict(bq,ridge(bs,ys));raw=kernel(x[support],ys,x[q]);torch.manual_seed(seed+777);scratch=fit(Net(rec),x[support],y[support]-5,40,seed+888);fine=copy.deepcopy(b);fine.head=nn.Linear(fine.head.in_features,5);fine=fit(fine,x[support],y[support]-5,40,seed+999)
  for regime in ('old','new_unlabeled','noise'):
   for budget in (64,256):
    rr=np.random.default_rng([seed,budget,{'old':1,'new_unlabeled':2,'noise':3}[regime]])
    u=rr.uniform(0,1,(budget//2,64)).astype(np.float32) if regime=='noise' else x[rr.choice(old if regime=='old' else remain,budget//2,replace=False)];v=np.clip(u+rr.normal(0,.12,u.shape),0,1).astype(np.float32);ax,ap=feat(a,u),feat(a,v);bx,bp=feat(b,u),feat(b,v);rx,rp=feat(random[rec],u),feat(random[rec],v);az=np.concatenate([ax,ap]);bz=np.concatenate([bx,bp]);rz=np.concatenate([rx,rp]);ly=predict(az,wd);n=len(u)
    def row(method,p,ms=0):rows.append(dict(seed=seed,donor=donor,recipient=rec,regime=regime,budget=budget,method=method,acc=float(balanced_accuracy_score(y[q]-5,p.argmax(1))),teacher_mse=float(np.mean((p-tq)**2)),fit_ms=ms))
    def timed(method,fn,qq=bq):
     start=time.perf_counter();w=fn();ms=(time.perf_counter()-start)*1000;row(method,predict(qq,w),ms);return w
    w=timed('bridge',lambda:transport(bz,az,wd));z=timed('distill',lambda:ridge(bz,ly));np.testing.assert_allclose(w,z,atol=1e-8)
    ww=timed('paired',lambda:augmented(bx,bp,ly[:n],ly[n:]));timed('shuffled',lambda:ridge(bz,ly[rr.permutation(budget)]));timed('random_recipient',lambda:ridge(rz,ly),rq)
    start=time.perf_counter();kp=kernel(bz,ly,bq);row('kernel_distill',kp,(time.perf_counter()-start)*1000)
    for name,p in [('teacher',tq),('supervised_ridge',direct),('raw_rbf',raw),('scratch',logits(scratch,x[q])),('fine_tune',logits(fine,x[q]))]:row(name,p)
    if seed==5101 and donor=='cnn' and regime=='old' and budget==256:
     e=Export(b,ww).eval();t=torch.jit.trace(e,torch.zeros(4,64));t.save(str(P/'model.pt'));np.savez_compressed(P/'probe.npz',x=x[q],y=y[q]-5,pred=predict(bq,ww))
 with (P/f'rows_{seed}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (P/f'meta_{seed}.json').write_text(json.dumps(meta,indent=2)+'\n');print(seed,len(rows),meta,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
