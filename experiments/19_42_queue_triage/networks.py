import numpy as np
from core import forward,canon
from scipy.optimize import linear_sum_assignment

def init(d,h,k,r):return (r.normal(0,1/np.sqrt(d),(d,h)),np.zeros(h),r.normal(0,.3/np.sqrt(h),(h,k)),np.zeros(k))
def train(x,y,m,steps,r,lr=.012,cls=False):
 p=[a.copy() for a in m];u=[np.zeros_like(a) for a in p];v=[np.zeros_like(a) for a in p]
 for i in range(1,steps+1):
  ids=r.integers(len(x),size=min(128,len(x)));xx=x[ids];yy=y[ids];w,b,o,c=p;a=xx@w+b;z=np.maximum(a,0);q=z@o+c
  if cls:q=np.exp(q-q.max(1,keepdims=True));q/=q.sum(1,keepdims=True)
  e=(q-yy)/len(xx);h=(e@o.T)*(a>0);g=[xx.T@h,h.sum(0),z.T@e,e.sum(0)]
  for j in range(4):u[j]=.9*u[j]+.1*g[j];v[j]=.999*v[j]+.001*g[j]**2;p[j]-=lr*(u[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1e-8)
 return tuple(p)
def align(ref,m,x=None):
 a=canon(ref);b=canon(m)
 if x is None:
  z=np.r_[a[0],a[1][None]];q=np.r_[b[0],b[1][None]];s=z.T@q
 else:
  z=np.maximum(x@a[0]+a[1],0);q=np.maximum(x@b[0]+b[1],0);z-=z.mean(0);q-=q.mean(0);s=(z/np.maximum(np.linalg.norm(z,axis=0),1e-12)).T@(q/np.maximum(np.linalg.norm(q,axis=0),1e-12))
 i,j=linear_sum_assignment(-s);j=j[np.argsort(i)];return a,(b[0][:,j],b[1][j],b[2][j],b[3])
def flatten(m):return np.concatenate([a.ravel() for a in m])
def unflat(v,m):
 out=[];i=0
 for a in m:out.append(v[i:i+a.size].reshape(a.shape));i+=a.size
 return tuple(out)
