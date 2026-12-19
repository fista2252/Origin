# Reproduce SFS-013 and SFS-014; Python 3.13, numpy, scikit-learn.
import os,csv,concurrent.futures
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
G=np.linspace(-1,1,161); E=np.linspace(-1,1,401)
def family(seed,kind):
 r=np.random.default_rng(seed); out=[]
 for i in range(8):
  t=i%4
  if kind=="source": f=(np.sin(r.uniform(1,8)*np.pi*G+r.uniform(-3,3)) if t==0 else np.maximum(0,G-r.uniform(-.8,.8)) if t==1 else np.tanh(r.uniform(1,4)*G+r.uniform(-1,1)) if t==2 else np.cos(r.uniform(1,7)*np.pi*G))
  else: f=(1/(1+np.exp(-r.uniform(2,8)*(G-r.uniform(-.5,.5)))) if t==0 else np.exp(-r.uniform(2,9)*(G-r.uniform(-.7,.7))**2) if t==1 else np.abs(G-r.uniform(-.8,.8)) if t==2 else np.sign(np.sin(r.uniform(2,9)*np.pi*G)))
  out.append((f-f.mean())/(f.std()+1e-9))
 return np.array(out)
def score(y,p): return float(np.mean((y-p)**2)/(np.var(y)+1e-12))
def fit(S,y,seed,n=32):
 r=np.random.default_rng(seed+999); ix=np.sort(r.choice(161,n,False)); x=G[ix,None]; ys=y[ix]+r.normal(0,.01,n); xe=E[:,None]
 B=PCA(n_components=6).fit(S).components_; bx=np.array([np.interp(E,G,z) for z in B]).T; bs=np.array([np.interp(G[ix],G,z) for z in B]).T; pca=bx@np.linalg.lstsq(bs,ys,rcond=1e-8)[0]
 R=np.random.default_rng(seed+777).normal(size=(10,161)); R/=np.linalg.norm(R,axis=1,keepdims=True)+1e-12; rx=np.array([np.interp(E,G,z) for z in R]).T; rs=np.array([np.interp(G[ix],G,z) for z in R]).T; rnd=rx@np.linalg.lstsq(rs,ys,rcond=1e-6)[0]
 poly=make_pipeline(PolynomialFeatures(12),Ridge(alpha=1e-3)).fit(x,ys).predict(xe); rbf=KernelRidge(alpha=1e-3,kernel="rbf",gamma=2.).fit(x,ys).predict(xe)
 yy=np.interp(E,G,y); return [score(yy,z) for z in [pca,rnd,poly,rbf]]
def run(q):
 exp,s=q; A=family(s*31+exp,"source"); r=np.random.default_rng(s*13+exp)
 if exp==13:
  B=family(s*47+exp,"target"); S=[]
  for _ in range(32):
   c=r.normal(size=8); c/=np.linalg.norm(c); z=c@A; S.append((z-z.mean())/(z.std()+1e-9))
  c=r.normal(size=8); c/=np.linalg.norm(c); y=c@B
  v=fit(np.array(S),y,s+exp)
  return dict(experiment=exp,seed=s,pca=v[0],random=v[1],poly=v[2],rbf=v[3])
 S=[]
 for _ in range(32):
  c=r.normal(size=8); c/=np.linalg.norm(c); z=c@A; S.append((z-z.mean())/(z.std()+1e-9))
 U=family(s*61+exp,"target"); U2=[]
 for _ in range(32):
  c=r.normal(size=8); c/=np.linalg.norm(c); z=c@U; U2.append((z-z.mean())/(z.std()+1e-9))
 c=r.normal(size=8); c/=np.linalg.norm(c); y=c@A
 a=fit(np.array(S),y,s+exp); b=fit(np.array(U2),y,s+exp)
 return dict(experiment=exp,seed=s,related_pca=a[0],unrelated_pca=b[0],random=a[1],poly=a[2],rbf=a[3])
if __name__=="__main__":
 jobs=[(e,s) for e in (13,14) for s in range(16)]
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as p: rows=list(p.map(run,jobs))
 rows.sort(key=lambda x:(x["experiment"],x["seed"])); fields=sorted(set().union(*(r.keys() for r in rows)))
 with open("results_crossfamily.csv","w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
 print("Completed",len(rows),"trials on 8 workers.")
