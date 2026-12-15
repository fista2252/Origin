import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,csv,time
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.datasets import load_digits,load_breast_cancer,load_diabetes
from sklearn.model_selection import train_test_split
from pathlib import Path
from networks import init,train
from core import forward
P=Path(__file__).parent
SEEDS=(6401,6407,6413)

def relative(p,q):return float(np.mean((p-q)**2)/max(np.mean(q*q),1e-15))
def write(name,rows):
 with (P/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def inv31():
 rows=[]
 for seed in SEEDS:
  r=np.random.default_rng(seed);a=r.normal(size=(64,12));g=a.T@a/64+.1*np.eye(12);b=r.normal(size=12);w0=r.normal(size=12);eta=.05
  for scale in (.1,.5,2,10):
   w=w0.copy();z=w0.copy()
   for _ in range(50):w=w-eta*(g@w-b);z=z-(eta/scale)*(scale*g@z-scale*b)
   rows.append(dict(exp=31,seed=seed,method='loss_lr_ambiguity',condition=scale,error=float(np.max(abs(w-z))),extra=relative(scale*g,g)))
  q=np.linalg.qr(r.normal(size=(12,12)))[0];u0=eta*b;u=q-eta*(g@q-b[:,None]);h=(q-u+u0[:,None])/eta;rows.append(dict(exp=31,seed=seed,method='known_lr_action',condition=1,error=relative(h,g@q),extra=0))
 return rows

def nonlinear32():
 import torch
 torch.set_num_threads(1);rows=[];d=load_diabetes();x=d.data*10;y=(d.target-d.target.mean())/d.target.std();
 for seed in SEEDS:
  r=np.random.default_rng(seed);tr,te=train_test_split(np.arange(len(x)),test_size=.3,random_state=seed);X=torch.tensor(x[tr],dtype=torch.float64);Y=torch.tensor(y[tr],dtype=torch.float64);D=10;H=12;dim=D*H+H+H+1
  for act in ('relu','tanh'):
   p=torch.tensor(r.normal(0,.2,dim),dtype=torch.float64,requires_grad=True);opt=torch.optim.Adam([p],lr=.02)
   def loss(v):
    h=X@v[:D*H].reshape(D,H)+v[D*H:D*H+H];h=torch.relu(h) if act=='relu' else torch.tanh(h);return ((h@v[D*H+H:-1]+v[-1]-Y)**2).mean()/2+.01*v.square().sum()/2
   for _ in range(60):opt.zero_grad();loss(p).backward();opt.step()
   p=p.detach();Hess=torch.autograd.functional.hessian(loss,p).numpy();diag=np.diag(Hess);test=r.normal(size=(dim,24));test/=np.linalg.norm(test,axis=0);truth=Hess@test
   for k in (4,16,48):
    q=np.linalg.qr(r.normal(size=(dim,k)))[0];eps=1e-4
    def grad(v):v=v.detach().requires_grad_(True);return torch.autograd.grad(loss(v),v)[0].detach().numpy()
    sec=np.column_stack([(grad(p+torch.tensor(eps*q[:,j]))-grad(p-torch.tensor(eps*q[:,j])))/(2*eps) for j in range(k)])
    # projection-only secants; symmetric extension and limited-memory BFGS use no true Hessian
    direct=sec@q.T;proj=direct+direct.T-q@(q.T@sec+sec.T@q)/2@q.T;B=np.eye(dim)*max(1e-4,np.median(np.linalg.norm(sec,axis=0)));count=0
    for s,v in zip(q.T,sec.T):
     ys=s@v;bs=B@s;sbs=s@bs
     if ys>1e-9 and sbs>1e-9:B+=np.outer(v,v)/ys-np.outer(bs,bs)/sbs;count+=1
    for name,pred in [('diagonal_oracle',diag[:,None]*test),('projection_secant',direct@test),('symmetric_secant',proj@test),('bfgs',B@test)]:rows.append(dict(exp=32,seed=seed,method=name,condition=f'{act}_{k}',error=relative(pred,truth),extra=count))
 return rows

def nonlinear37():
 rows=[]
 for dataset,loader in [('digits',load_digits),('cancer',load_breast_cancer)]:
  d=loader();x=d.data;y=d.target
  if dataset=='digits':y=(y%2).astype(int)
  for seed in SEEDS:
   r=np.random.default_rng(seed);tr,te=train_test_split(np.arange(len(x)),test_size=.3,random_state=seed,stratify=y);sd=x[tr].std(0);sd=np.maximum(sd,max(1e-6,np.median(sd[sd>0])*.05));x=np.clip((x-x[tr].mean(0))/sd,-8,8);w=r.normal(size=(x.shape[1],32))/np.sqrt(x.shape[1]);z=np.c_[np.ones(len(x)),np.maximum(x@w+r.uniform(-.5,.5,32),0)];a=z[tr];t=y[tr];q=z[te];yt=y[te];dim=z.shape[1]
   def fit(a,t,l):
    def f(v):u=a@v;return np.mean(np.logaddexp(0,u)-t*u)+l*(v@v)/2,a.T@(expit(u)-t)/len(a)+l*v
    return minimize(f,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-9}).x
   base=fit(a,t,.01);p=expit(a@base);h=(a.T*(p*(1-p)))@a/len(a);g=a.T@(p-t)/len(a)
   for k in (8,16,24):
    idx=np.r_[0,1+r.permutation(32)[:k]];omit=np.setdiff1d(np.arange(dim),idx)
    for lam in (.03,.3):
     ref=fit(a[:,idx],t,lam);old=base[idx]; # Taylor expansion around full head; fix removed weights at zero
     b=old-np.linalg.solve(h[np.ix_(idx,idx)]+lam*np.eye(len(idx)),g[idx]-h[np.ix_(idx,omit)]@base[omit]+lam*old)
     for name,weights in [('masked',old),('quadratic_reconstruct',b),('direct_refit',ref)]:
      u=q[:,idx]@weights;err=relative(u,q[:,idx]@ref);loss=float(np.mean(np.logaddexp(0,u)-yt*u));rows.append(dict(exp=37,seed=seed,method=name,condition=f'{dataset}_{k}_{lam}',error=err,extra=loss))
 return rows

def audit38():
 rows=[];d=load_digits();x=d.data/16;y=d.target
 for seed in SEEDS:
  r=np.random.default_rng(seed);tr,te=train_test_split(np.arange(len(y)),test_size=.3,random_state=seed,stratify=y);s=tr[y[tr]<5];q=te[np.isin(y[te],[8,9])];m=train(x[s],np.eye(5)[y[s]],init(64,24,5,r),180,r,cls=True);# arbitrary fixed source-derived score, no source 8/9
  pred=forward(x[q],m)[:,0]>forward(x[q],m)[:,1];truth=y[q]==8;acc=float(np.mean(pred==truth));comp=float(np.mean(pred==~truth));rows.extend([dict(exp=38,seed=seed,method='semantics_A',condition='same_descriptor',error=acc,extra=min(acc,comp)),dict(exp=38,seed=seed,method='semantics_B',condition='same_descriptor',error=comp,extra=min(acc,comp))])
 return rows

def grammar39():
 from sklearn.preprocessing import PolynomialFeatures
 rows=[]
 for seed in SEEDS:
  r=np.random.default_rng(seed)
  for f in ('quadratic','cubic','periodic','discontinuous'):
   x=r.uniform(-1,1,(1088,5));w=r.normal(size=5);z=x@w
   y={'quadratic':x[:,0]*x[:,1]+.5*x[:,2],'cubic':x[:,0]*x[:,1]*x[:,2]+.5*x[:,3],'periodic':np.sin(3*z)+.2*x[:,4],'discontinuous':(z>0).astype(float)+.2*x[:,4]}[f];q=x[64:];yq=y[64:]
   for n in (32,64):
    a=x[:n];t=y[:n];pp=PolynomialFeatures(3);p=pp.fit_transform(a);pq=pp.transform(q);c=np.linalg.solve(p.T@p+.02*n*np.eye(p.shape[1]),p.T@t);keep=np.abs(c)>.08*np.max(abs(c));cc=np.linalg.lstsq(p[:,keep],t,rcond=1e-6)[0];base=np.c_[np.ones(n),a];bq=np.c_[np.ones(len(q)),q];lin=np.linalg.solve(base.T@base+.02*n*np.eye(6),base.T@t)
    d=((a[:,None]-a[None])**2).sum(2);dq=((q[:,None]-a[None])**2).sum(2);scale=np.median(d[d>0]);best=(np.inf,None)
    for l in (.1,1,10):
     for lam in (.0001,.01,.1):
      K=np.exp(-d/(l*scale));inv=np.linalg.inv(K+lam*np.eye(n));coef=inv@t;loo=np.mean((coef/np.diag(inv))**2)
      if loo<best[0]:best=(loo,np.exp(-dq/(l*scale))@coef)
    for method,pred in [('sparse_poly',pq[:,keep]@cc),('dense_poly',pq@c),('linear_ridge',bq@lin),('rbf_loo',best[1])]:rows.append(dict(exp=39,seed=seed,method=method,condition=f'{f}_{n}',error=float(np.mean((pred-yq)**2)/np.var(yq)),extra=int(keep.sum())))
 return rows
if __name__=='__main__':write('objective.csv',inv31()+nonlinear32()+nonlinear37()+audit38()+grammar39())
