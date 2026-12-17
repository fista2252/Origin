import json,platform,time,numpy as np,torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

def gram_iso(W):
 n=np.linalg.norm(W,axis=1); d=n[:,None]*n[None,:]; c=np.clip(W@W.T/np.maximum(d,1e-300),-1,1); a=np.arccos(c); return d*(np.sin(a)+(np.pi-a)*c)/(2*np.pi)
def choose(G,V,k):
 rem=G@V; diag=np.diag(G).copy(); L=np.zeros((len(G),k)); sel=[]
 for j in range(k):
  score=np.sum(rem**2,axis=1)/np.maximum(diag,1e-15)
  if sel: score[sel]=-np.inf
  i=int(np.argmax(score)); sel.append(i); den=np.sqrt(max(diag[i],1e-15)); a=(G[:,i]-L[:,:j]@L[i,:j])/den; L[:,j]=a; rem-=a[:,None]*(rem[i]/den); diag=np.maximum(diag-a*a,0)
 return np.asarray(sel)
def fit(G,V,s):
 A=G[np.ix_(s,s)]; lam=1e-8*max(float(np.trace(A))/len(s),1e-12); return np.linalg.solve(A+lam*np.eye(len(s)),G[:,s]@V)
def run():
 torch.set_num_threads(1); X,y=load_digits(return_X_y=True); tr,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=7319,stratify=y); sc=StandardScaler().fit(X[tr]); Xtr=sc.transform(X[tr]).astype(np.float32); Xte=sc.transform(X[te]).astype(np.float32); rows=[]; teachers=[]
 for seed in (731,733,739,743,751):
  torch.manual_seed(seed); m=torch.nn.Sequential(torch.nn.Linear(64,96,bias=False),torch.nn.ReLU(),torch.nn.Linear(96,10)); opt=torch.optim.Adam(m.parameters(),lr=.01); xt=torch.tensor(Xtr); yy=torch.tensor(y[tr],dtype=torch.long); t=time.perf_counter()
  for _ in range(180):
   opt.zero_grad(); loss=torch.nn.functional.cross_entropy(m(xt),yy); loss.backward(); opt.step()
  train_s=time.perf_counter()-t
  with torch.no_grad(): T=m(torch.tensor(Xte)).numpy()
  W=m[0].weight.detach().numpy().astype(np.float64); V=m[2].weight.detach().numpy().T.astype(np.float64); b=m[2].bias.detach().numpy().astype(np.float64); Q=np.maximum(Xte.astype(np.float64)@W.T,0); teachers.append({'seed':seed,'accuracy':accuracy_score(y[te],T.argmax(1)),'train_seconds':train_s}); H=np.maximum(Xtr.astype(np.float64)@W.T,0); Gs=H.T@H/len(H); rng=np.random.default_rng(seed+9000); ix=rng.choice(len(H),128,replace=False); G128=H[ix].T@H[ix]/len(ix); denom=max(float(np.mean((T-T.mean(0))**2)),1e-12)
  for k in (24,48):
   for name,G in (('isotropic_gaussian',gram_iso(W)),('source_empirical_full',Gs),('source_empirical_128',G128)):
    s=choose(G,V,k); coef=fit(G,V,s); P=Q[:,s]@coef+b; rows.append({'seed':seed,'width':k,'method':name,'accuracy':accuracy_score(y[te],P.argmax(1)),'logit_nmse':float(np.mean((P-T)**2)/denom),'selected':len(s)})
 return {'dataset':'sklearn_digits','split_seed':7319,'teacher_seeds':[731,733,739,743,751],'hidden':96,'epochs':180,'train_n':len(tr),'test_n':len(te),'teachers':teachers,'rows':rows,'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'threads':torch.get_num_threads()}}
if __name__=='__main__': print(json.dumps(run(),indent=2))
