import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np, csv, time
from sklearn.datasets import load_digits,load_breast_cancer,load_diabetes
from sklearn.model_selection import train_test_split
from core import recover
from pathlib import Path
P=Path(__file__).parent

def data(name,seed):
 d={'digits':load_digits,'cancer':load_breast_cancer,'diabetes':load_diabetes}[name]();x=d.data;y=d.target;tr,te=train_test_split(np.arange(len(y)),test_size=.3,random_state=seed,stratify=None if name=='diabetes' else y);mu=x[tr].mean(0);sd=x[tr].std(0);sd=np.maximum(sd,max(1e-6,np.median(sd[sd>0])*.05));x=np.clip((x-mu)/sd,-8,8);y=(y-y[tr].mean())[:,None]/y[tr].std() if name=='diabetes' else np.eye(len(np.unique(y)))[y];return x[tr],x[te],y[tr],y[te]
def nmse(a,b):return float(np.mean((a-b)**2)/max(np.mean(b*b),1e-12))
def solve(g,b,idx,lam=.1):return np.linalg.solve(g[np.ix_(idx,idx)]+lam*np.eye(len(idx)),b[idx])
def qdesign(g,k,kind,r):
 d=len(g)
 if kind=='coord':return np.eye(d)[:,r.permutation(d)[:k]]
 if kind=='ortho':return np.linalg.qr(r.normal(size=(d,k)))[0]
 if kind=='gauss':return r.normal(size=(d,k))/np.sqrt(d)
 # privileged pivoted Cholesky directions
 e=np.diag(g).copy();c=np.zeros((d,k));ids=[]
 for j in range(k):
  i=int(e.argmax());ids.append(i);c[:,j]=(g[:,i]-c[:,:j]@c[i,:j])/np.sqrt(max(e[i],1e-12));e-=c[:,j]**2;e[ids]=-np.inf
 return np.eye(d)[:,ids]
def write(rows,name):
 with (P/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 rows=[]
 for name in ('digits','cancer','diabetes'):
  for seed in (6101,6107,6113):
   r=np.random.default_rng(seed);x,xq,y,yq=data(name,seed);w=r.normal(size=(x.shape[1],48))/np.sqrt(x.shape[1]);b=r.uniform(-1,1,48);z=np.c_[np.ones(len(x)),np.maximum(x@w+b,0)];zq=np.c_[np.ones(len(xq)),np.maximum(xq@w+b,0)];d,m=z.shape[1],y.shape[1];idx=np.r_[0,1+r.permutation(48)[:24]];start=time.perf_counter();g=z.T@z/len(z);B=z.T@y/len(z);stat_ms=(time.perf_counter()-start)*1e3;ref=zq[:,idx]@solve(g,B,idx);full=solve(g,B,np.arange(d),.03);packed=8*(d*(d+1)//2+d*m)
   def record(exp,method,k,prec,rep,err,bytes_,ms,extra=0):rows.append(dict(exp=exp,dataset=name,seed=seed,method=method,rank=k,precision=prec,repeats=rep,relative_mse=err,bytes=bytes_,ms=ms,extra=extra))
   start=time.perf_counter();p=zq[:,idx]@solve(g,B,idx);record(19,'direct_packed',d,'fp64',1,nmse(p,ref),packed,stat_ms+(time.perf_counter()-start)*1e3)
   start=time.perf_counter();zz=z[:,idx];p=zq[:,idx]@np.linalg.solve(zz.T@zz/len(z)+.1*np.eye(len(idx)),zz.T@y/len(z));record(19,'direct_refit',d,'fp64',1,nmse(p,ref),0,(time.perf_counter()-start)*1e3)
   record(19,'masked',d,'fp64',1,nmse(zq[:,idx]@full[idx],ref),8*d*m,0)
   # full-batch probe evaluations from known initial weights; actual full gradient calls.
   eta=.05;lam=.03;start=time.perf_counter();g0=-z.T@y/len(z);q=np.eye(d); # use one scalar output per direction, known cross moment from m zero starts
   grads=np.column_stack([z.T@(z@q[:,j]-y[:,0])/len(z)+lam*q[:,j] for j in range(d)]);end=q-eta*grads;Bhat=-g0;ghat=(q-end)/eta+Bhat[:,:1]-lam*q;gg=recover(q,ghat);p=zq[:,idx]@solve(gg,Bhat,idx);record(19,'full_coordinate_pairs',d,'fp64',1,nmse(p,ref),8*(2*d*d+2*d*m),(time.perf_counter()-start)*1e3)
   for k in (4,8,16,32,49):
    for kind in ('coord','ortho','gauss','pivot_privileged'):
     start=time.perf_counter();q=qdesign(g,k,kind,r);Y=g@q;gg=recover(q,Y);p=zq[:,idx]@solve(gg,B,idx);record(20,kind,k,'fp64',1,nmse(p,ref),8*(d*k+d*m),(time.perf_counter()-start)*1e3)
   # stochastic independent batches for each probe and zero probe; compare equal sample-row count direct covariance
   q=np.linalg.qr(r.normal(size=(d,d)))[0]
   for batch in (64,256):
    for repeat in (1,4,16,64):
     start=time.perf_counter();ids=r.integers(len(z),size=(d+1,repeat,batch));# paired plus/minus evaluations on same minibatch isolate covariance; B from independent zero probes
     b0=(z[ids[0]].reshape(-1,d).T@y[ids[0]].reshape(-1,m))/(repeat*batch)
     YY=np.empty_like(q)
     for j in range(d):
      zz=z[ids[j+1]].reshape(-1,d);YY[:,j]=zz.T@(zz@q[:,j])/len(zz)
     raw=YY@q.T;raw=(raw+raw.T)/2;v,U=np.linalg.eigh(raw);gg=(U*np.maximum(v,0))@U.T;p=zq[:,idx]@solve(gg,b0,idx);record(21,f'paired_secant_b{batch}',d,'fp64',repeat,nmse(p,ref),packed,(time.perf_counter()-start)*1e3,2*(d+1)*repeat*batch)
     start=time.perf_counter();gg=.95*gg+.05*np.diag(np.diag(gg));p=zq[:,idx]@solve(gg,b0,idx);record(21,f'shrunk_b{batch}',d,'fp64',repeat,nmse(p,ref),packed,(time.perf_counter()-start)*1e3,2*(d+1)*repeat*batch)
     start=time.perf_counter();# equal gradient row evaluations, distinct rows
     jj=r.integers(len(z),size=2*(d+1)*repeat*batch);zz=z[jj];gg=zz.T@zz/len(zz);bb=zz.T@y[jj]/len(zz);p=zq[:,idx]@solve(gg,bb,idx);record(21,f'direct_sample_b{batch}',d,'fp64',repeat,nmse(p,ref),packed,(time.perf_counter()-start)*1e3,len(jj))
   q=np.eye(d);e=q-eta*(g@q-B[:,:1]+lam*q);zero=eta*B
   def quant(a,mode):
    if mode=='fp64':return a.copy()
    if mode=='fp16':return a.astype(np.float16).astype(float)
    s=max(np.max(np.abs(a))/127,1e-12);return np.round(a/s).clip(-127,127)*s
   for prec,sz in [('fp64',8),('fp16',2),('int8',1)]:
    for scale in (1,2):
     start=time.perf_counter();a,ee,bb=quant(q,prec),quant(e,prec),quant(zero,prec)/(eta*scale);yy=(a-ee)/(eta*scale)+bb[:,:1]-lam*a;gg=recover(a,yy);p=zq[:,idx]@solve(gg,bb,idx);record(22,'known_lr' if scale==1 else 'wrong_lr',d,prec,1,nmse(p,ref),sz*(2*d*d+d*m)+(24 if prec=='int8' else 0),(time.perf_counter()-start)*1e3)
   print(name,seed,flush=True)
 write(rows,'statistics.csv')
if __name__=='__main__':main()
