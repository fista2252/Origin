import torch as T, numpy as np, json,time
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
T.set_num_threads(2)
P=33

def descriptor(c,s):
 d=T.zeros(8)
 if c>=0:d[c]=1
 if s>=0:d[4+s]=1
 return d

def labels(t,c,s):
 return ((t[:,0]==c) if c>=0 else T.ones(len(t),dtype=T.bool)) & ((t[:,1]==s) if s>=0 else T.ones(len(t),dtype=T.bool))

class Generator(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;self.shared=nn.Sequential(nn.Linear(8,32),nn.GELU());self.base=nn.Linear(32,P)
  if mode.startswith('dense'):
   h=192 if mode=='dense_total' else 48;self.dense=nn.Sequential(nn.Linear(32,h),nn.GELU(),nn.Linear(h,P))
  else:
   self.w1=nn.Parameter(T.randn(8,32,24)/32**.5);self.b1=nn.Parameter(T.zeros(8,24));self.w2=nn.Parameter(T.randn(8,24,P)/24**.5);self.b2=nn.Parameter(T.zeros(8,P));self.router=nn.Linear(32,8);self.register_buffer('random_routes',T.rand(256,8))
 def route(self,d):
  if self.mode=='semantic':return d/d.sum(1,keepdim=True)
  l=self.random_routes[(d*2**T.arange(8)).sum(1).long()] if self.mode=='random' else self.router(self.shared(d))
  if self.mode=='soft':return l.softmax(1)
  v,i=l.topk(2,dim=1);return T.zeros_like(l).scatter(1,i,v.softmax(1))
 def forward(self,d):
  h=self.shared(d);y=self.base(h)
  if self.mode.startswith('dense'):return y+self.dense(h)
  a=self.route(d);v,i=a.topk(8 if self.mode=='soft' else 2,dim=1);z=F.gelu(T.einsum('bi,bkih->bkh',h,self.w1[i])+self.b1[i]);return y+((T.einsum('bkh,bkho->bko',z,self.w2[i])+self.b2[i])*v[:,:,None]).sum(1)

def images(n,pairs,seed):
 r=np.random.default_rng(seed);t=np.array(pairs)[r.integers(len(pairs),size=n)];y,x=np.mgrid[:16,:16];X=x[None]-r.uniform(5.5,9.5,(n,1,1));Y=y[None]-r.uniform(5.5,9.5,(n,1,1));R=r.uniform(3,5,(n,1,1));m=np.stack([X*X+Y*Y<=R*R,np.maximum(abs(X),abs(Y))<=R*.85,abs(X)+abs(Y)<=R*1.2,(Y>=-R)&(Y<=R)&(abs(X)<=(Y+R)*.65)],1)[np.arange(n),t[:,1]];c=np.array([[1,.14,.12],[.12,1,.18],[.15,.2,1],[1,.85,.12]]);a=r.uniform(.65,1,(n,1,1,1))*c[t[:,0],:,None,None]*m[:,None]+r.uniform(0,.13,(n,3,1,1));a+=r.normal(0,.09,a.shape);return T.tensor(a.clip(0,1),dtype=T.float32),T.tensor(t)

def fit(f,t,tasks,seed,reps=4):
 g=T.Generator().manual_seed(seed);d=T.stack([descriptor(*p) for p in tasks for _ in range(reps)]);Y=T.stack([labels(t,*p) for p in tasks for _ in range(reps)]).float();idx=T.randint(len(f),(len(d),512),generator=g);x=f[idx];y=Y.gather(1,idx);p=y.mean(1,keepdim=True);bal=T.where(y>0,.5/p.clamp_min(.001),.5/(1-p).clamp_min(.001));w=nn.Parameter(T.randn(len(d),P,generator=g)*.1);o=T.optim.Adam([w],lr=.03)
 for _ in range(100):
  z=T.einsum('tnp,tp->tn',x,w);loss=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*bal).mean()+.001*w.square().mean();o.zero_grad();loss.backward();o.step()
 return d,w.detach()

def score(w,f,t,tasks):
 a=[]
 for i,p in enumerate(tasks):
  y=labels(t,*p);z=f@w[i];a.append([float(.5*(F.softplus(-z[y]).mean()+F.softplus(z[~y]).mean())),average_precision_score(y.numpy(),z.numpy()),float(.5*((z[y]<0).float().mean()+(z[~y]>=0).float().mean()))])
 return dict(zip(['bce','ap','ber'],np.mean(a,0).tolist()))

def experiment(zoo):
 T.manual_seed(zoo);pairs=[(c,s) for c in range(4) for s in range(4)];test=[(c,(c+zoo)%4) for c in range(4)];seen=[p for p in pairs if p not in test];aux=[(c,-1) for c in range(4)]+[(-1,s) for s in range(4)];b=nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(256,32));h=nn.Linear(32,8);o=T.optim.Adam(list(b.parameters())+list(h.parameters()),lr=.004);x,t=images(2400,seen,100*zoo+1)
 for _ in range(8):
  for ix in T.randperm(len(x)).split(128):
   p=h(b(x[ix]));l=F.cross_entropy(p[:,:4],t[ix,0])+F.cross_entropy(p[:,4:],t[ix,1]);o.zero_grad();l.backward();o.step()
 def features(p,n,seed):
  x,t=images(n,p,seed)
  with T.no_grad():return b(x),t
 f,t=features(seen,2200,100*zoo+2);mu=f.mean(0);sd=f.std(0).clamp_min(.05)
 def norm(f):return T.cat([(f-mu)/sd,T.ones(len(f),1)],1)
 f=norm(f);dt,wt=fit(f,t,seen,100*zoo+3);da,wa=fit(f,t,aux,100*zoo+4);ef,et=features(pairs,2200,100*zoo+5);ef=norm(ef);rf,rt=features(pairs,2200,100*zoo+6);_,ref=fit(norm(rf),rt,test,100*zoo+7,1);td=T.stack([descriptor(*p) for p in test]);mean=wt.mean(0);std=wt.std(0).clamp_min(.03);rows=[]
 def log(m,a,s,w,g=None):
  r=dict(zoo=zoo,seed=s,method=m,arm=a,**score(w,ef,et,test));
  if g is not None:r.update(params=sum(p.numel() for p in g.parameters()),routes=None if m.startswith('dense') else g.route(td).detach().tolist())
  rows.append(r)
 log('reference','trained',-1,ref);dist=T.cdist(td,dt);log('nearest','target',-1,wt[dist.argmin(1)]);log('mean_nearest','target',-1,T.stack([wt[q==q.min()].mean(0) for q in dist]));
 def ridge(d,w):
  d=T.cat([d,T.ones(len(d),1)],1);q=T.cat([td,T.ones(len(td),1)],1);return q@T.linalg.solve(d.T@d+.05*T.eye(9),d.T@w)
 log('ridge','target',-1,ridge(dt,wt));log('ridge','real',-1,ridge(T.cat([dt,da]),T.cat([wt,wa])));av=wa.reshape(8,4,P).mean(1);A=T.stack([av[c]+av[4+s] for c,s in seen]);B=wt.reshape(12,4,P).mean(1);scale=((A-A.mean(0))*(B-B.mean(0))).sum()/(A-A.mean(0)).square().sum();log('arithmetic','real',-1,T.stack([scale*(av[c]+av[4+s])+B.mean(0)-scale*A.mean(0) for c,s in test]));
 for seed in range(2):
  r=T.Generator().manual_seed(8000+seed);steps=120;ix=T.randint(len(dt),(steps,32),generator=r);ia=T.randint(len(da),(steps,32),generator=r);replay=T.randint(len(dt),(steps,32),generator=r);wrong=wa[T.randperm(len(wa),generator=r)];rand=wa.mean(0)+T.randn(wa.shape,generator=r)*wa.std(0).clamp_min(.03)
  for m in ['dense_total','dense_active','soft','learned','semantic','random']:
   for a in ['target','real','wrong_label','random_weights']:
    T.manual_seed(12000+seed);g=Generator(m);o=T.optim.AdamW(g.parameters(),lr=.002)
    for j in range(steps):
     d=T.cat([dt[ix[j]],dt[replay[j]] if a=='target' else da[ia[j]]]);w=T.cat([wt[ix[j]],wt[replay[j]] if a=='target' else {'real':wa,'wrong_label':wrong,'random_weights':rand}[a][ia[j]]]);l=F.mse_loss(g(d),(w-mean)/std)
     if m=='learned':l=l+.02*8*(g.router(g.shared(d)).softmax(1).mean(0)*(g.route(d)>0).float().mean(0)/2).sum()
     o.zero_grad();l.backward();o.step()
    with T.no_grad():log(m,a,seed,g(td)*std+mean,g)
  print('completed',zoo,seed,flush=True)
 return rows
if __name__=='__main__':
 start=time.perf_counter();rows=[]
 for z in [1,2]:
  rows+=experiment(z);open('results.json','w').write(json.dumps(dict(rows=rows,seconds=time.perf_counter()-start,torch=T.__version__),indent=2))
