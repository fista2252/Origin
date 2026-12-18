"""Weight-only transport of positively canonicalized ReLU units."""
import numpy as np

def canonical(a,v,c):
 s=np.maximum(np.linalg.norm(a,axis=1),1e-12)
 return np.c_[a/s[:,None],v*s/3.],float(c)

def logits(x,state):
 z,c=state
 return np.maximum(np.c_[x,np.ones(len(x))]@z[:,:-1].T,0)@(3*z[:,-1])+c

def fit_map(a,r,q,ridge=.1):
 a,r,q=map(np.asarray,(a,r,q)); g=a.T@a; scale=max(np.trace(g)/len(g),1e-12)
 return q@np.linalg.solve(g+ridge*scale*np.eye(len(g)),a.T@r)

def pick(a,q,k,method,rng):
 if method=='random':return rng.choice(len(a),k,replace=False).tolist()
 a=np.asarray(a); q=np.asarray(q)
 a=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
 q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
 if method=='nearest':
  scores=np.mean(np.max(np.abs(np.einsum('bnd,qd->bnq',a,q)),axis=1),axis=1)
  return np.argsort(-scores,kind='stable')[:k].tolist()
 if method!='coverage':raise ValueError(method)
 gs=np.einsum('bni,bnj->bij',a,a); g=.1*np.eye(a.shape[-1]); selected=[]
 for _ in range(k):
  scores=[float(np.sum(q.T*np.linalg.solve(g+gs[i],q.T))) if i not in selected else np.inf for i in range(len(a))]
  i=int(np.argmin(scores));selected.append(i);g=g+gs[i]
 return selected

def construct(anchor,bank,ids,method='linear',rng=None):
 q,c=anchor; a=np.concatenate([bank[i][0][0] for i in ids]);r=np.concatenate([bank[i][1][0]-bank[i][0][0] for i in ids]); dc=np.mean([bank[i][1][1]-bank[i][0][1] for i in ids])
 if method=='shuffle':r=r[rng.permutation(len(r))]
 if method=='mean':delta=np.broadcast_to(r.mean(0),q.shape)
 elif method=='retrieve':
  aa=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12);qq=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12);delta=r[np.argmax(qq@aa.T,axis=1)]
 else:delta=fit_map(np.c_[a,np.ones(len(a))],r,np.c_[q,np.ones(len(q))])
 return q+delta,c+dc
