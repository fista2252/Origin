import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,csv,time
from scipy.optimize import linear_sum_assignment
from core import forward,canon,circular_interp
from networks import init,train,flatten,unflat
from pathlib import Path
P=Path(__file__).parent
F=('sine','softsign','product');A=np.arange(12)*np.pi/6;Q=(np.arange(6)*2+.5)*np.pi/6;FOUR=np.array([0,3,6,9]);SEEDS=(6301,6307,6313)
def examples(f,a,r,n):
 x=r.uniform(-1,1,(n,8));z=np.cos(a)*x[:,0]+np.sin(a)*x[:,1];v=-np.sin(a)*x[:,0]+np.cos(a)*x[:,1]
 if f=='sine':y=np.sin(2*z)+.25*x[:,2]*x[:,3]
 elif f=='softsign':y=1.6*z/(.35+abs(z))+.25*x[:,2]*x[:,3]
 else:y=1.5*z*v+.5*z+.25*x[:,2]*x[:,3]
 return x,y[:,None]
def bank_fit(f,a,r):
 x,y=examples(f,a,r,512);m=init(8,16,1,r);start=time.perf_counter();early=train(x,y,m,20,r);last=train(x,y,early,80,r);return early,last,(time.perf_counter()-start)*1e3

def desc(a):return np.array([1,np.cos(a),np.sin(a),np.cos(2*a),np.sin(2*a)])
def dist(a,b):return abs((np.asarray(a)-b+np.pi)%(2*np.pi)-np.pi)
def fit_predict(records,a,f,canonical,indicators=False):
 m=[canon(q[2]) if canonical else q[2] for q in records];z=np.stack([desc(q[1]) for q in records]);d=desc(a)
 if indicators:z=np.c_[z,np.eye(3)[[F.index(q[0]) for q in records]]];d=np.r_[d,np.eye(3)[F.index(f)]]
 w=np.stack([flatten(q) for q in m]);beta=np.linalg.solve(z.T@z+.01*len(z)*np.eye(z.shape[1]),z.T@w);return unflat(d@beta,m[0])
def fix_early(early,late):
 w,b,v,c=early;s=np.maximum(np.sqrt((w*w).sum(0)+b*b),1e-12);p=np.lexsort(np.vstack([b/s,w/s]));x,y,z,t=late;return canon(early),(x[:,p]/s[p],y[p]/s[p],z[p]*s[p,None],t.copy())
def forecast(e,src_e,src_l,aligned):
 if not aligned:return tuple(t+(v-u) for t,u,v in zip(e,src_e,src_l))
 target=canon(e);se,sl=fix_early(src_e,src_l);u=np.r_[target[0],target[1][None]];v=np.r_[se[0],se[1][None]];i,j=linear_sum_assignment(-(u.T@v));j=j[np.argsort(i)]
 def order(m):return m[0][:,j],m[1][j],m[2][j],m[3]
 return tuple(t+(v-u) for t,u,v in zip(target,order(se),order(sl)))
def main():
 rows=[]
 for seed in SEEDS:
  r=np.random.default_rng(seed);bank={};extra={}
  for f in F:
   for i,a in enumerate(A):bank[f,i]=bank_fit(f,a,r)
   for i in FOUR:
    for j in (0,1):extra[f,i,j]=bank_fit(f,A[i],r)
  for f in F:
   full=[(f,a,bank[f,i][1]) for i,a in enumerate(A)];four=[full[i] for i in FOUR];same=four+[(f,A[i],extra[f,i,j][1]) for i in FOUR for j in (0,1)];mix=four+[(g,A[i],bank[g,i][1]) for g in F if g!=f for i in FOUR]
   for j,a in enumerate(Q):
    x,y=examples(f,a,r,512);xq,yq=examples(f,a,r,512);m0=init(8,16,1,r);m10=train(x,y,m0,10,r);e=train(x,y,m10,10,r);start=time.perf_counter();last=train(x,y,e,80,r);trainms=(time.perf_counter()-start)*1e3
    def row(exp,name,m,ms=0):
     p=forward(xq,m);rows.append(dict(exp=exp,seed=seed,family=f,angle=float(a),method=name,nmse=float(np.mean((p-yq)**2)/np.var(yq)),ms=ms))
    row(27,'target_reference',last,trainms)
    for name,recs in [('full12',full),('same4',four),('homo12_matched',same),('hetero12_matched',mix)]:
     for canonical in (False,True):
      start=time.perf_counter();m=fit_predict(recs,a,f,canonical);row(27,name+('_canonical' if canonical else '_flat'),m,(time.perf_counter()-start)*1e3)
     if name=='hetero12_matched':row(27,name+'_family_indicator',fit_predict(recs,a,f,True,True))
    for name,recs in [('full12',full),('same4',four)]:
     row(27,name+'_nearest',min(recs,key=lambda q:dist(q[1],a))[2]);row(27,name+'_interp',unflat(circular_interp(np.array([q[1] for q in recs]),np.stack([flatten(canon(q[2])) for q in recs]),a),canon(recs[0][2])))
    near=np.argsort(dist(A,a))[:6];rand=r.choice(12,6,False);far=[int(near[0])]
    for _ in range(5):
     ds=np.min(np.stack([dist(A,A[k]) for k in far]),axis=0);ds[far]=-1;far.append(int(ds.argmax()))
    for name,ids in [('nearest6',near),('random6',rand),('coverage6',far),('all12',range(12))]:row(28,name,fit_predict([full[k] for k in ids],a,f,True))
    i=int(np.argmin(dist(A,a)));se,sl,_=bank[f,i];row(29,'hold',e);row(29,'unaligned',forecast(e,se,sl,False));row(29,'aligned',forecast(e,se,sl,True));row(29,'aligned_hetero',forecast(e,*bank[F[(F.index(f)+1)%3],i][:2],True));row(29,'self_extrapolate',tuple(t+.5*(t-u) for t,u in zip(e,m10)));row(29,'continued',last,trainms)
    # Different H5 comparator: mean across source task histories and nearest aligned; no target examples for forecast.
    start=time.perf_counter();m=forecast(e,se,sl,True);row(30,'aligned_nearest',m,(time.perf_counter()-start)*1e3);start=time.perf_counter();preds=[forecast(e,*bank[f,k][:2],True) for k in range(12)];m=tuple(np.mean(np.stack([q[k] for q in preds]),axis=0) for k in range(4));row(30,'aligned_mean',m,(time.perf_counter()-start)*1e3);row(30,'hold',e);row(30,'continued',last,trainms);row(30,'self_extrapolate',tuple(t+.5*(t-u) for t,u in zip(e,m10)))
  print(seed,flush=True)
 with (P/'generator.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
