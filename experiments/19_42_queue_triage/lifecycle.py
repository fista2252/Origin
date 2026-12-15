import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,time,csv,io,sys
from pathlib import Path
from statistics import data
P=Path(__file__).parent

def pred(z,a):return np.c_[np.ones(len(z)),np.maximum(z@a['W']+a['b'],0)]@a['coef']
def write(rows):
 with (P/'lifecycle.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 rows=[];rep_rows=[]
 for name in ('digits','cancer','diabetes'):
  for seed in (6601,6607,6613):
   r=np.random.default_rng(seed);t=time.perf_counter();x,q,y,yq=data(name,seed);W=r.normal(size=(x.shape[1],48))/np.sqrt(x.shape[1]);b=r.uniform(-1,1,48);z=np.c_[np.ones(len(x)),np.maximum(x@W+b,0)];prep=(time.perf_counter()-t)*1000;d,m=z.shape[1],y.shape[1];sets=[np.r_[0,1+r.permutation(48)[:k]] for _ in range(3) for k in (8,16,24,32)];ref=[]
   for idx in sets:
    zz=z[:,idx];ref.append(np.c_[np.ones(len(q)),np.maximum(q@W[:,idx[1:]-1]+b[idx[1:]-1],0)]@np.linalg.solve(zz.T@zz/len(z)+.1*np.eye(len(idx)),zz.T@y/len(z)))
   for rep in range(3):
    for method in (('refit','shared_stats') if (seed+rep)%2 else ('shared_stats','refit')):
     start=time.perf_counter();t=start
     if method=='shared_stats':g=z.T@z/len(z);B=z.T@y/len(z)
     setup=(time.perf_counter()-t)*1000;fit=ser=score=0.;sizes=0;errors=[]
     for i,idx in enumerate(sets):
      t=time.perf_counter()
      if method=='shared_stats':a=g[np.ix_(idx,idx)];bb=B[idx]
      else:zz=z[:,idx];a=zz.T@zz/len(z);bb=zz.T@y/len(z)
      coef=np.linalg.solve(a+.1*np.eye(len(idx)),bb);fit+=(time.perf_counter()-t)*1000
      t=time.perf_counter();buf=io.BytesIO();np.savez(buf,W=W[:,idx[1:]-1],b=b[idx[1:]-1],coef=coef);sizes+=buf.tell();buf.seek(0)
      with np.load(buf,allow_pickle=False) as ar:loaded={key:ar[key] for key in ar.files}
      assert np.isfinite(loaded['coef']).all();ser+=(time.perf_counter()-t)*1000;t=time.perf_counter();p=pred(q,loaded);error=float(np.mean((p-ref[i])**2)/max(np.mean(ref[i]**2),1e-12));errors.append(error);score+=(time.perf_counter()-t)*1000
      if seed==6601 and rep==0 and method=='shared_stats' and i==0:
       np.savez(P/f'life_model_{name}.npz',**loaded);np.savez(P/f'life_probe_{name}.npz',x=q,pred=p)
     total=(time.perf_counter()-start)*1000+prep;rows.append(dict(exp=41,dataset=name,seed=seed,repeat=rep,method=method,targets=len(sets),common_prep_ms=prep,setup_ms=setup,fit_ms=fit,serialize_reload_ms=ser,infer_validate_ms=score,total_ms=total,shared_payload_bytes=8*(d*(d+1)//2+d*m) if method=='shared_stats' else z.nbytes+y.nbytes,export_bytes=sizes,max_relative_mse=max(errors)))
   print(name,seed,flush=True)
 write(rows)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='replay':
  for n in ('digits','cancer','diabetes'):
   with np.load(P/f'life_model_{n}.npz',allow_pickle=False) as a,np.load(P/f'life_probe_{n}.npz',allow_pickle=False) as b:
    p=pred(b['x'],a);np.testing.assert_allclose(p,b['pred'],atol=1e-10,rtol=1e-10);print(n,np.max(abs(p-b['pred'])))
 else:main()
