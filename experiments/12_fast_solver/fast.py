"""Batched screening and separable, small-grid nonlinear construction."""
import itertools
import numpy as np
from scipy.optimize import least_squares
from solver import predict, terms

def fast_ranks(z,y,multi=True):
 n=len(y);yc=y-y.mean();out=[]
 for k in range(1,min(3,z.shape[1])+1):
  ids=list(itertools.combinations(range(z.shape[1]),k));tt=[terms(i) if multi else tuple((j,) for j in i) for i in ids]
  a=np.stack([np.prod(z[:,np.asarray(column)],axis=2).T for column in zip(*tt)],axis=-1)
  mu=a.mean(1);sd=np.maximum(a.std(1),1e-12);a=(a-mu[:,None])/sd[:,None];at=a.transpose(0,2,1)
  inf=np.linalg.solve(at@a+.001*n*np.eye(a.shape[-1]),at);beta=inf@yc;pred=np.einsum('cnp,cp->cn',a,beta);h=np.einsum('cnp,cpn->cn',a,inf)+1/n
  score=np.mean(((pred-yc)/np.maximum(1-h,1e-9))**2,1)*(1+.12*(a.shape[-1]-1));b=beta/sd
  out.extend((float(score[i]),ids[i],dict(kind='poly',ids=ids[i],terms=tt[i],bias=float(y.mean()-mu[i]@b[i]),coef=b[i])) for i in range(len(ids)))
 return sorted(out,key=lambda r:r[0])

def fit_grid(z,y,kind,screen,refine=False):
 ym=y.mean();ys=max(y.std(),1e-12);yc=(y-ym)/ys;best=(float('inf'),None)
 for ids in screen:
  k=len(ids);a=z[:,ids];mu=a.mean(0);sd=np.maximum(a.std(0),1e-9);a=(a-mu)/sd;d=np.linalg.lstsq(a,yc,rcond=None)[0];d=d/max(np.linalg.norm(d),1e-9)
  grid=np.array(list(itertools.product((.35,.7,1.,1.5,2.,3.,4.),(-1.,-.5,0.,.5,1.))))
  t=(a@d)[None,:]*grid[:,0,None]+grid[:,1,None]
  cols=[np.ones_like(t),np.tanh(t),t]
  if kind=='bent':cols.append(np.sqrt(t*t+.2))
  h=np.stack(cols,axis=-1);ht=h.transpose(0,2,1);c=np.linalg.solve(ht@h+.0004*np.eye(h.shape[-1]),(ht@yc)[...,None]).squeeze(-1);e=np.sum((np.einsum('gnp,gp->gn',h,c)-yc)**2,1)+.0004*np.sum(c*c,1)+.0004*np.sum(grid*grid,1)
  j=int(e.argmin());p=np.r_[d*grid[j,0],grid[j,1],c[j]];score=e[j]+.004*len(p)
  if score<best[0]:best=(score,dict(kind=kind,ids=ids,mu=mu,sd=sd,ym=ym,ys=ys,p=p))
 s=best[1]
 if refine:
  a=(z[:,s['ids']]-s['mu'])/s['sd'];k=len(s['ids']);p=s['p'];
  def fun(p):
   t=a@p[:k]+p[k];v=p[k+1:];f=v[0]+v[1]*np.tanh(t)+v[2]*t
   if kind=='bent':f+=v[3]*np.sqrt(t*t+.2)
   return np.r_[f-yc,.02*p]
  def jac(p):
   t=a@p[:k]+p[k];v=p[k+1:];th=np.tanh(t);der=v[1]*(1-th**2)+v[2];cols=[np.ones(len(t)),th,t]
   if kind=='bent':der+=v[3]*t/np.sqrt(t*t+.2);cols.append(np.sqrt(t*t+.2))
   return np.vstack([np.column_stack([a*der[:,None],der,*cols]),.02*np.eye(len(p))])
  q=least_squares(fun,np.clip(p,-7.999,7.999),jac=jac,bounds=(-8,8),max_nfev=18,ftol=1e-5,xtol=1e-5,gtol=1e-5).x
  if np.sum(fun(q)**2)<np.sum(fun(p)**2):s['p']=q
 return s

def adaptive_fast(z,y,refine=False):
 folds=np.array_split(np.random.default_rng(311).permutation(len(y)),3);p=np.zeros(len(y));idx=np.arange(len(y));saved=[]
 for va in folds:
  tr=np.setdiff1d(idx,va);r=fast_ranks(z[tr],y[tr]);p[va]=predict(z[va],r[0][2]);saved.append((tr,va,r))
 base=np.mean((p-y)**2)/max(y.var(),1e-12);chosen='poly';scores={'poly':base}
 if base>.025:
  screens=[list(dict.fromkeys([x[1] for x in fast_ranks(z[tr],y[tr],False)[:2]+r[:2]])) for tr,va,r in saved]
  for kind in ('tanh','bent'):
   for (tr,va,r),screen in zip(saved,screens):p[va]=predict(z[va],fit_grid(z[tr],y[tr],kind,screen,refine))
   scores[kind]=np.mean((p-y)**2)/max(y.var(),1e-12)
  k=min(scores,key=scores.get)
  if scores[k]<=.8*base and base-scores[k]>=.012:chosen=k
 r=fast_ranks(z,y)
 if chosen=='poly':return r[0][2]
 screen=list(dict.fromkeys([x[1] for x in fast_ranks(z,y,False)[:2]+r[:2]]))
 return fit_grid(z,y,chosen,screen,refine)
