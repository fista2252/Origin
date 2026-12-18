import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import itertools,json,time,csv,copy,hashlib,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from solver import select_poly,nonlinear,adaptive,predict,kernel
DIM,WIDTH,DONORS=8,64,12

def uniform(r,n):return r.uniform(-1,1,(n,DIM)).astype(np.float32)
def truths(x,seed):
 r=np.random.default_rng(seed);d=r.normal(size=(DIM,DONORS,4));d/=np.linalg.norm(d,axis=0);p,q,v,s=np.einsum('nd,dkj->jnk',x,d)*np.sqrt(3);a,b,c,e=r.uniform(-.6,.6,(4,DONORS));return (np.sin(1.3*p+a)+.72*np.tanh(1.2*q+.3*p+b)+.46*np.sin(.75*v*q+c)+.44*np.cos(1.05*s-.45*p+e)).astype(np.float32)
class Bank(nn.Module):
 def __init__(self,n):
  super().__init__();self.W=nn.ParameterList();self.B=nn.ParameterList()
  for i,o in zip([DIM,WIDTH,WIDTH,WIDTH],[WIDTH,WIDTH,WIDTH,1]):
   self.W.append(nn.Parameter(torch.empty(n,i,o).uniform_(-i**-.5,i**-.5)));self.B.append(nn.Parameter(torch.empty(n,1,o).uniform_(-i**-.5,i**-.5)))
 def forward(self,x):
  for i in range(3):x=F.gelu(x@self.W[i]+self.B[i],approximate='tanh')
  return (x@self.W[3]+self.B[3]).squeeze(-1)
 def branch(self,i):
  net=nn.Sequential(nn.Linear(DIM,WIDTH),nn.GELU(approximate='tanh'),nn.Linear(WIDTH,WIDTH),nn.GELU(approximate='tanh'),nn.Linear(WIDTH,WIDTH),nn.GELU(approximate='tanh'),nn.Linear(WIDTH,1))
  with torch.no_grad():
   for l,w,b in zip(net[::2],self.W,self.B):l.weight.copy_(w[i].T);l.bias.copy_(b[i,0])
  return net

def response(bank,x):
 with torch.no_grad():return bank(torch.from_numpy(x).expand(bank.W[0].shape[0],-1,-1)).T.numpy().astype(float)
def train(seed):
 start=time.perf_counter();r=np.random.default_rng(seed+71);torch.manual_seed(seed+17);x=uniform(r,8192);y=np.concatenate([truths(x,seed),truths(x,seed+900)],1);mu=y.mean(0);sd=y.std(0);x=torch.tensor(x);y=torch.tensor(((y-mu)/sd).T.copy());b=Bank(24);random=copy.deepcopy(b).eval();opt=torch.optim.Adam(b.parameters(),lr=.003)
 for step in range(500):
  if step in (330,440):opt.param_groups[0]['lr']*=.4
  ix=torch.randint(8192,(256,));opt.zero_grad(set_to_none=True);loss=(b(x[ix].expand(24,-1,-1))-y[:,ix]).square().mean();loss.backward();opt.step()
 b.eval();xp=uniform(r,1024);yp=(np.concatenate([truths(xp,seed),truths(xp,seed+900)],1)-mu)/sd;error=np.mean((response(b,xp)-yp)**2,axis=0)/yp.var(0);return b,random,mu,sd,dict(seed=seed,source_seconds=time.perf_counter()-start,source_nmse=error.tolist(),source_params=sum(p.numel() for p in b.parameters())//24)

def tasks(seed,mu,sd):
 used=set()
 for family,fs,arity in [('pair',6701,2),('triple',6702,3),('link',6703,3),('asymmetric',6704,3)]:
  groups=[g for g in itertools.combinations(range(DONORS),arity) if g not in used];np.random.default_rng([seed,fs]).shuffle(groups);groups=groups[:4];used.update(groups)
  for gi,g in enumerate(groups):
   for t in (6711,6713):
    r=np.random.default_rng([seed,fs,t,*g]);x=uniform(r,1088);z=(truths(x,seed)-mu[:12])/sd[:12];a=z[:,g];signed=lambda n,lo,hi:r.uniform(lo,hi,n)*r.choice([-1,1],n);v=a@signed(arity,.30,.80)
    if family=='pair':y=v+signed(1,.70,1.35)[0]*a.prod(1)
    elif family=='triple':y=v+np.stack([a[:,i]*a[:,j] for i,j in itertools.combinations(range(3),2)],1)@signed(3,.20,.60)+signed(1,.50,.90)[0]*a.prod(1)
    elif family=='link':y=np.tanh(r.uniform(1.,2.5)*v+r.uniform(-.5,.5))+.15*v
    else:y=.70*v+.80*(np.sqrt(v*v+.15)-np.sqrt(.15))+.10*np.sin(2.15*v)
    yield family,g,gi,t,x,y+r.uniform(-.35,.35),z

class Export(nn.Module):
 def __init__(self,bank,s):
  super().__init__();self.kind=s['kind'];self.branches=nn.ModuleList(bank.branch(i) for i in s['ids']);self.requires_grad_(False)
  if self.kind=='poly':
   ids={i:k+1 for k,i in enumerate(s['ids'])};self.register_buffer('terms',torch.tensor([[ids[i] for i in t]+[0]*(3-len(t)) for t in s['terms']]));self.register_buffer('coef',torch.tensor(s['coef'],dtype=torch.float32));self.register_buffer('bias',torch.tensor(s['bias'],dtype=torch.float32))
  else:
   for k in ('mu','sd','ym','ys','p'):self.register_buffer(k,torch.tensor(s[k],dtype=torch.float32))
 def forward(self,x):
  z=torch.stack([b(x).squeeze(1) for b in self.branches],1)
  if self.kind=='poly':
   z=torch.cat([torch.ones_like(z[:,:1]),z],1);return z[:,self.terms].prod(2)@self.coef+self.bias
  k=len(self.branches);p=self.p;t=((z-self.mu)/self.sd)@p[:k]+p[k];v=p[k+1:];f=v[0]+v[1]*torch.tanh(t)+v[2]*t
  if self.kind=='bent':f=f+v[3]*torch.sqrt(t*t+.2)
  return self.ym+self.ys*f

def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);start=time.perf_counter();rows=[];sources=[];exports=[];Path('exports').mkdir(exist_ok=True)
 for seed in ([int(sys.argv[1])] if len(sys.argv)>1 else (31003,32003,33003)):
  cache=Path(f'bank_{seed}.pt')
  if cache.exists():
   saved=torch.load(cache,weights_only=False);bank=Bank(24);bank.load_state_dict(saved['bank']);rand=Bank(24);rand.load_state_dict(saved['rand']);mu,sd,info=saved['mu'],saved['sd'],saved['info']
  else:
   bank,rand,mu,sd,info=train(seed);torch.save(dict(bank=bank.state_dict(),rand=rand.state_dict(),mu=mu,sd=sd,info=info),cache)
  sources.append(info);print('SOURCE',seed,info['source_seconds'],np.median(info['source_nmse'][:12]),flush=True)
  for i,(family,g,gi,t,x,y,z) in enumerate(tasks(seed,mu,sd)):
   if len(sys.argv)>2 and not int(sys.argv[2])<=i<int(sys.argv[3]):continue
   tr=response(bank,x);zr=response(rand,x)[:,:12];zu=tr[:,12:];zt=tr[:,:12]
   for n in (32,64):
    yq=y[64:];ys=y[:n]
    def save(name,pred,s,elapsed):
     rows.append(dict(bank=seed,family=family,group='-'.join(map(str,g)),task=t,support=n,method=name,nmse=float(np.mean((pred-yq)**2)/yq.var()),fit_ms=elapsed*1000,kind=s['kind'] if s else '',selected='-'.join(map(str,s['ids'])) if s else '',exact_group=int(tuple(s['ids'])==g) if s else ''))
    for name,zz,fn in [('poly',zt,select_poly),('tanh',zt,lambda a,b:nonlinear(a,b,'tanh')),('bent',zt,lambda a,b:nonlinear(a,b,'bent')),('adaptive',zt,adaptive),('random_adaptive',zr,adaptive),('unrelated_adaptive',zu,adaptive),('exact_poly',z,select_poly),('exact_adaptive',z,adaptive)]:
     b=time.perf_counter();s=fn(zz[:n],ys);elapsed=time.perf_counter()-b;p=predict(zz[64:],s);save(name,p,s,elapsed)
     if name=='adaptive' and family=='link' and gi==0 and t==6711 and n==64:
      model=Export(bank,s).eval();b=time.perf_counter();m=torch.jit.trace(model,torch.zeros(17,DIM));path=Path('exports')/f'{seed}.pt';torch.jit.save(m,str(path));elapsed=time.perf_counter()-b;np.savez_compressed(path.with_suffix('.npz'),x=x[64:],y=yq,pred=p,support_x=x[:n],support_y=ys);exports.append(dict(bank=seed,kind=s['kind'],selected=s['ids'],params=sum(p.numel() for p in model.parameters())+sum(v.numel() for k,v in model.named_buffers() if k!='terms'),export_ms=elapsed*1000,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    b=time.perf_counter();p=kernel(x[:n],ys,x[64:]);save('raw_rbf',p,None,time.perf_counter()-b)
   if (i+1)%8==0:print('SCORED',seed,i+1,'/32',round(time.perf_counter()-start,1),flush=True)
  tag=f'_{seed}_{sys.argv[2]}' if len(sys.argv)>2 else ''
  with open(f'results{tag}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
  Path(f'sources{tag}.json').write_text(json.dumps(sources,indent=2));Path(f'exports{tag}.json').write_text(json.dumps(exports,indent=2))
 print('DONE',len(rows),time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
