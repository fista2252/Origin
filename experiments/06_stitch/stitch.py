import torch
from torch import nn
import torch.nn.functional as F
class Net(nn.Module):
 def __init__(self,k):
  super().__init__(); self.conv=nn.Conv2d(1,12,3,padding=1); self.head=nn.Linear(192,k)
 def features(self,x): return F.avg_pool2d(self.conv(x).relu(),2)
 def forward(self,x): return self.head(self.features(x).flatten(1))
 def descriptor(self): return torch.cat([self.conv.weight.flatten(1),self.conv.bias[:,None]],1).detach()
def fit_adapter(x,y,ridge=1e-3):
 x=x.permute(0,2,3,1).reshape(-1,x.size(1)); y=y.permute(0,2,3,1).reshape(-1,y.size(1)); x=torch.cat([x,torch.ones_like(x[:,:1])],1).double(); y=y.double(); r=torch.eye(x.shape[1],dtype=x.dtype)*ridge*len(x); r[-1,-1]=0; return torch.linalg.solve(x.T@x+r,x.T@y).T.float()
def apply_adapter(x,a): return F.conv2d(x,a[:,:-1,None,None],a[:,-1])
def pair_split(n,h): return ([(i,j) for i in range(n) for j in range(n) if i!=j],[(i,j) for i in range(n,n+h) for j in range(n,n+h) if i!=j])
class Hyper(nn.Module):
 def __init__(self):
  super().__init__(); self.enc=nn.Sequential(nn.Linear(10,16),nn.SiLU(),nn.Linear(16,16)); self.edge=nn.Sequential(nn.Linear(66,32),nn.SiLU(),nn.Linear(32,1)); self.bias=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))
 def forward(self,s,t):
  a,b=self.enc(s),self.enc(t); sa=a.mean(1,keepdim=True); tb=b.mean(1,keepdim=True); n,m=s.shape[1],t.shape[1]; expand=lambda x:x.expand(-1,m,n,-1)
  cos=F.cosine_similarity(t[:,:,None,:9],s[:,None,:,:9],dim=-1); dist=(t[:,:,None,:]-s[:,None,:,:]).square().mean(-1)
  edges=self.edge(torch.cat([expand(a[:,None]),expand(b[:,:,None]),expand(sa[:,None]),expand(tb[:,:,None]),cos[...,None],dist[...,None]],-1)).squeeze(-1)
  bias=self.bias(torch.cat([b,sa.expand(-1,m,-1),tb.expand(-1,m,-1)],-1)); return torch.cat([edges,bias],-1)
