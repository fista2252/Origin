import time,json,csv,itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
class Res(nn.Module):
 def __init__(self,a,b):
  super().__init__(); self.main=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1)); self.skip=nn.Conv2d(a,b,1)
 def forward(self,x): return F.relu(self.main(x)+self.skip(x))
class Net(nn.Module):
 def __init__(self,arch,nclasses):
  super().__init__(); a,b=((8,12),(12,20),(10,16))[arch]; self.first=nn.Sequential(nn.Conv2d(1,a,3,padding=1),nn.ReLU())
  if arch==0: self.block=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU())
  elif arch==1: self.block=nn.Sequential(Res(a,b),Res(b,b))
  else: self.block=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1,groups=b),nn.ReLU(),nn.Conv2d(b,b,1),nn.ReLU())
  self.head=nn.Linear(b*64,nclasses)
 def features(self,x,cut):
  z=self.first(x); return z if cut==0 else self.block(z)
 def tail(self,z,cut): return self.head((self.block(z) if cut==0 else z).flatten(1))
 def forward(self,x): return self.tail(self.features(x,1),1)
def fit(x,y,lam=.001):
 x=x.permute(0,2,3,1).reshape(-1,x.shape[1]).double(); y=y.permute(0,2,3,1).reshape(-1,y.shape[1]).double(); mx=x.mean(0); my=y.mean(0); x=x-mx; y=y-my
 w=torch.linalg.solve(x.T@x/len(x)+lam*torch.eye(x.shape[1],dtype=x.dtype),x.T@y/len(x)); return w.float(),(my-mx@w).float()
def apply(x,a):
 w,b=a; return (x.permute(0,2,3,1)@w+b).permute(0,3,1,2).contiguous()
def labels(y,t): return y if t==0 else y%2 if t==1 else (y>=5).long()
def train(arch,t,x,y,seed):
 torch.manual_seed(seed); n=Net(arch,10 if t==0 else 2); opt=torch.optim.Adam(n.parameters(),lr=.003)
 for ep in range(20):
  for ids in torch.randperm(len(x)).split(128):
   loss=F.cross_entropy(n(x[ids]),labels(y[ids],t)); opt.zero_grad(); loss.backward(); opt.step()
 return n.eval()
def probes(seed,n=512):
 g=torch.Generator().manual_seed(seed); u=torch.rand(n,1,8,8,generator=g); low=F.interpolate(torch.rand(n,1,2,2,generator=g),size=(8,8),mode='bilinear',align_corners=False); sparse=(torch.rand(n,1,8,8,generator=g)>.8).float()*torch.rand(n,1,8,8,generator=g); mixed=torch.cat([u[:n//4],low[:n//4],sparse[:n//4],torch.zeros(n//4,1,8,8)])
 return {'uniform':u,'smooth':low,'sparse':sparse,'mixed':mixed}
@torch.no_grad()
def run(zoo):
 torch.set_num_threads(1); start=time.perf_counter(); d=load_digits(); x=torch.tensor(d.images[:,None]/16,dtype=torch.float32); y=torch.tensor(d.target); trainidx,testidx=train_test_split(np.arange(len(x)),test_size=.25,random_state=42,stratify=y); trainidx,calidx=train_test_split(trainidx,test_size=.23,random_state=43,stratify=y[trainidx]); rows=[]; modelrows=[]
 models={}; data={'real':x[calidx],**probes(100+zoo),'test':x[testidx]}
 for arch,t in itertools.product(range(3),range(3)):
  with torch.enable_grad(): n=train(arch,t,x[trainidx],y[trainidx],1000*zoo+arch*10+t)
  models[arch,t]=n; acc=(n(data['test']).argmax(1)==labels(y[testidx],t)).float().mean().item(); modelrows.append(dict(zoo=zoo,arch=arch,task=t,accuracy=acc,params=sum(p.numel() for p in n.parameters())))
 torch.save({str(k):n.state_dict() for k,n in models.items()},f'zoo_{zoo}.pt')
 acts={(k,cut,kind):m.features(v,cut) for k,m in models.items() for cut in (0,1) for kind,v in data.items()}
 for (ka,ma),(kb,mb) in itertools.permutations(models.items(),2):
  if ka[0]==kb[0]: continue
  target=labels(y[testidx],kb[1]); intact=(mb(data['test']).argmax(1)==target).float().mean().item()
  for cut in (0,1):
   xt=acts[ka,cut,'test']; yt=acts[kb,cut,'test']; a,b=xt.shape[1],yt.shape[1]; methods={'identity':(torch.eye(a,b),torch.zeros(b))}
   g=torch.Generator().manual_seed(10000*zoo+100*ka[0]+10*ka[1]+3*kb[0]+kb[1]+cut); methods['random']=(torch.randn(a,b,generator=g)/a**.5,torch.zeros(b))
   for kind in ('uniform','smooth','sparse','mixed','real'): methods[kind]=fit(acts[ka,cut,kind],acts[kb,cut,kind])
   for name,adapter in methods.items():
    pred=mb.tail(apply(xt,adapter),cut); acc=(pred.argmax(1)==target).float().mean().item(); rows.append(dict(zoo=zoo,source_arch=ka[0],source_task=ka[1],target_arch=kb[0],target_task=kb[1],cut=cut,method=name,accuracy=acc,intact=intact,adapter_params=(a+1)*b))
 with open(f'zoo_{zoo}.json','w') as f: json.dump({'rows':rows,'models':modelrows,'seconds':time.perf_counter()-start,'splits':{'train':len(trainidx),'calibration':len(calidx),'test':len(testidx)}},f,indent=2)
 print('zoo',zoo,'seconds',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
 import sys
 run(int(sys.argv[1]) if len(sys.argv)>1 else 0)
