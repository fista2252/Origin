"""Recover ridge sufficient statistics from regularized checkpoint families."""
import numpy as np

def recover(w,ds,rcond=1e-10):
 w=np.asarray(w,dtype=np.float64);ds=np.asarray(ds,dtype=np.float64)
 x=np.concatenate([v-w[0] for v in w[1:]],axis=1)
 y=np.concatenate([ds[0,:,None]*w[0]-d[:,None]*v for d,v in zip(ds[1:],w[1:])],axis=1)
 u,s,vt=np.linalg.svd(x,full_matrices=False);keep=s>s[0]*rcond if len(s) and s[0]>0 else np.zeros(len(s),dtype=bool)
 h=(y@vt[keep].T/s[keep])@u[:,keep].T
 h=(h+h.T)/2;ev,q=np.linalg.eigh(h);h=(q*np.maximum(ev,0))@q.T
 return h,(h+np.diag(ds[0]))@w[0],int(keep.sum()),float(s[0]/s[keep][-1]) if keep.any() else float('inf')

def compile_head(g,b,ids,lam):
 ids=np.asarray(ids,dtype=int);return np.linalg.solve(g[np.ix_(ids,ids)]+lam*np.eye(len(ids)),b[ids])
