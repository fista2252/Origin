import itertools
import numpy as np
from scipy.optimize import least_squares

def terms(ids): return tuple(t for k in range(1,len(ids)+1) for t in itertools.combinations(ids,k))
def feat(z,ts): return np.stack([z[:,t].prod(1) for t in ts],axis=1)
def ranks(z,y,multi=True):
 n=len(y);yc=y-y.mean();out=[]
 for k in range(1,min(3,z.shape[1])+1):
  ids=list(itertools.combinations(range(z.shape[1]),k));tt=[terms(i) if multi else tuple((j,) for j in i) for i in ids]
  a=np.stack([feat(z,t) for t in tt]);mu=a.mean(1);sd=np.maximum(a.std(1),1e-12);a=(a-mu[:,None])/sd[:,None];at=a.transpose(0,2,1);inf=np.linalg.solve(at@a+.001*n*np.eye(a.shape[-1]),at);beta=inf@yc;pred=np.einsum('cnp,cp->cn',a,beta);h=np.einsum('cnp,cpn->cn',a,inf)+1/n
  score=np.mean(((pred-yc)/np.maximum(1-h,1e-9))**2,1)*(1+.12*(a.shape[-1]-1));b=beta/sd
  out.extend((float(score[i]),ids[i],dict(kind='poly',ids=ids[i],terms=tt[i],bias=float(y.mean()-mu[i]@b[i]),coef=b[i])) for i in range(len(ids)))
 return sorted(out,key=lambda r:r[0])
def select_poly(z,y):return ranks(z,y)[0][2]
def predict(z,s):
 if s['kind']=='poly':return s['bias']+feat(z,s['terms'])@s['coef']
 a=(z[:,s['ids']]-s['mu'])/s['sd'];p=s['p'];k=len(s['ids']);t=a@p[:k]+p[k];v=p[k+1:];f=v[0]+v[1]*np.tanh(t)+v[2]*t
 if s['kind']=='bent':f+=v[3]*np.sqrt(t*t+.2)
 return s['ym']+s['ys']*f

def nonlinear(z,y,kind,screen=None):
 if screen is None:screen=list(dict.fromkeys([x[1] for x in ranks(z,y,False)[:2]+ranks(z,y,True)[:2]]))
 ym=y.mean();ys=max(y.std(),1e-12);yc=(y-ym)/ys;best=(float('inf'),None)
 for ids in screen:
  k=len(ids);a=z[:,ids];mu=a.mean(0);sd=np.maximum(a.std(0),1e-9);a=(a-mu)/sd;d=np.linalg.lstsq(a,yc,rcond=None)[0];d=d/max(np.linalg.norm(d),1e-9)
  def residual(p):
   t=a@p[:k]+p[k];v=p[k+1:];f=v[0]+v[1]*np.tanh(t)+v[2]*t
   if kind=='bent':f+=v[3]*np.sqrt(t*t+.2)
   return np.r_[f-yc,.02*p]
  def jac(p):
   t=a@p[:k]+p[k];v=p[k+1:];th=np.tanh(t);der=v[1]*(1-th**2)+v[2];cols=[np.ones(len(t)),th,t]
   if kind=='bent':der+=v[3]*t/np.sqrt(t*t+.2);cols.append(np.sqrt(t*t+.2))
   J=np.column_stack([a*der[:,None],der,*cols]);return np.vstack([J,.02*np.eye(len(p))])
  for scale in (1.,2.):
   p=np.r_[d*scale,0.,0.,.9,.1,([0.] if kind=='bent' else [])]
   q=least_squares(residual,p,jac=jac,bounds=(-8,8),max_nfev=45,ftol=1e-5,xtol=1e-5,gtol=1e-5).x
   score=np.sum(residual(q)**2)+.004*(len(q));
   if score<best[0]:best=(score,dict(kind=kind,ids=ids,mu=mu,sd=sd,ym=ym,ys=ys,p=q))
 return best[1]

def adaptive(z,y,details=False):
 folds=np.array_split(np.random.default_rng(311).permutation(len(y)),3);p=np.zeros(len(y));idx=np.arange(len(y));saved=[]
 for va in folds:
  tr=np.setdiff1d(idx,va);r=ranks(z[tr],y[tr]);p[va]=predict(z[va],r[0][2]);saved.append((tr,va,r))
 base=np.mean((p-y)**2)/max(y.var(),1e-12);chosen='poly';scores={'poly':base}
 if base>.025:
  for kind in ('tanh','bent'):
   for tr,va,r in saved:
    screen=list(dict.fromkeys([x[1] for x in ranks(z[tr],y[tr],False)[:2]+r[:2]]));p[va]=predict(z[va],nonlinear(z[tr],y[tr],kind,screen))
   scores[kind]=np.mean((p-y)**2)/max(y.var(),1e-12)
  k=min(scores,key=scores.get)
  if scores[k]<=.8*base and base-scores[k]>=.012:chosen=k
 result=select_poly(z,y) if chosen=='poly' else nonlinear(z,y,chosen)
 return (result,scores) if details else result

def kernel(z,y,q):
 mu=z.mean(0);sd=np.maximum(z.std(0),1e-9);z=(z-mu)/sd;q=(q-mu)/sd;dist=lambda a,b:np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)-2*a@b.T,0);d=dist(z,z);dq=dist(q,z);med=max(np.median(d[np.triu_indices(len(z),1)]),1e-8);best=(float('inf'),None)
 for f in (.25,1,4,16):
  K=np.exp(-d/(med*f));Kq=np.exp(-dq/(med*f));Kmean=K.mean(0);Kc=K-Kmean-K.mean(1)[:,None]+K.mean();e,V=np.linalg.eigh(Kc);e=np.maximum(e,0);yc=y-y.mean()
  for l in (1e-5,.001,.01,.1,1.):
   inv=1/(e+l);dual=V@((V.T@yc)*inv);r=dual/np.maximum(V**2@inv-1/(len(y)*l),1e-9);score=r@r
   if score<best[0]:best=(score,y.mean()+(Kq-Kmean)@dual)
 return best[1]
