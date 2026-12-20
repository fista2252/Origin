# Reproduction script for SFS-005 through SFS-012. Python 3.13, numpy, scipy, scikit-learn.
import os, json, csv, time, concurrent.futures, warnings
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
GRID=np.linspace(-1,1,161); EVAL=np.linspace(-1,1,401)
def norm_rows(A): return A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
def make_atoms(seed,n_atoms=8):
 r=np.random.default_rng(seed); out=[]
 for i in range(n_atoms):
  t=i%4
  if t==0: f=np.sin(r.uniform(1,8)*np.pi*GRID+r.uniform(-np.pi,np.pi))
  elif t==1: f=np.maximum(0,GRID-r.uniform(-.8,.8))
  elif t==2: f=np.tanh(r.uniform(1,4)*GRID+r.uniform(-1,1))
  else: f=np.cos(r.uniform(1,7)*np.pi*GRID)
  out.append((f-f.mean())/(f.std()+1e-9))
 return np.array(out)
def make_target(A,seed,op,depth=1):
 r=np.random.default_rng(seed); a,b,c=A[r.choice(len(A),3,replace=False)]
 z=r.normal()*a+r.normal()*b+r.normal()*c
 if op=='mix': return z
 if op=='max': return np.maximum(a,b)+.25*c
 if op=='product': return a*b+.2*c
 if op=='tanh': return np.tanh(1.5*z)
 if op=='absdiff': return np.abs(a-b)+.15*c
 if op=='nested':
  y=z
  for _ in range(depth): y=np.tanh(1.2*y)+.15*np.roll(y,3)
  return y
 if op=='threshold': return (z>np.median(z)).astype(float)
 if op=='division': return a/(.35+np.abs(b))+.1*c
def nmse(y,p): return float(np.mean((y-p)**2)/(np.var(y)+1e-12))
def fit(method,S,target,seed,n,noise):
 r=np.random.default_rng(seed+100003); ids=np.sort(r.choice(len(GRID),n,replace=False))
 x=GRID[ids,None]; y=target[ids]+r.normal(0,noise,len(ids)); xe=EVAL[:,None]
 if method=='pca':
  B=PCA(n_components=min(6,len(S))).fit(S).components_
  Bx=np.array([np.interp(EVAL,GRID,q) for q in B]).T
  Bs=np.array([np.interp(GRID[ids],GRID,q) for q in B]).T
  pred=Bx@np.linalg.lstsq(Bs,y,rcond=1e-8)[0]
 elif method=='random':
  B=norm_rows(np.random.default_rng(seed+777).normal(size=(10,len(GRID))))
  Bx=np.array([np.interp(EVAL,GRID,q) for q in B]).T
  Bs=np.array([np.interp(GRID[ids],GRID,q) for q in B]).T
  pred=Bx@np.linalg.lstsq(Bs,y,rcond=1e-6)[0]
 elif method=='poly':
  m=make_pipeline(PolynomialFeatures(12),Ridge(alpha=1e-3)).fit(x,y); pred=m.predict(xe)
 else:
  m=KernelRidge(alpha=1e-3,kernel='rbf',gamma=2.0).fit(x,y); pred=m.predict(xe)
 return nmse(np.interp(EVAL,GRID,target),pred)
def run(t):
 e,s,op,noise,n=t; A=make_atoms(s*19+e); r=np.random.default_rng(s*31+e)
 S=[]
 for _ in range(32):
  c=r.normal(size=len(A)); c/=np.linalg.norm(c)+1e-9; f=c@A+r.normal(0,noise,len(GRID))
  S.append((f-f.mean())/(f.std()+1e-9))
 target=make_target(A,s*37+e,op,3 if op=='nested' else 1)
 return {'experiment':e,'seed':s,'operator':op,'noise':noise,'support':n,**{m:fit(m,np.array(S),target,s+e*1000,n,noise) for m in ['pca','random','poly','rbf']}}
if __name__=='__main__':
 specs=[(1,'mix',0.,16),(2,'max',0.,16),(3,'product',0.,16),(4,'tanh',.02,16),(5,'absdiff',.02,16),(6,'nested',.02,16),(7,'threshold',.02,24),(8,'division',.02,24)]
 trials=[(e,s,o,no,n) for e,o,no,n in specs for s in range(8)]
 start=time.time()
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex: rows=list(ex.map(run,trials))
 rows.sort(key=lambda x:(x['experiment'],x['seed']))
 with open('results.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
 print(json.dumps({'trials':len(rows),'workers':8,'seconds':time.time()-start},indent=2))
