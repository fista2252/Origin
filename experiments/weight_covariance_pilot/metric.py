"""Teacher-weight-derived covariance heuristic, not a recovered data covariance."""
import numpy as np

def gram(w,cov):
    a=w@cov@w.T
    n=np.sqrt(np.maximum(np.diag(a),0)); d=np.outer(n,n)
    cos=np.clip(a/np.maximum(d,1e-300),-1,1); angle=np.arccos(cos)
    return d*(np.sin(angle)+(np.pi-angle)*cos)/(2*np.pi)

def prior(w,v,mode):
    d=w.shape[1]; norm=np.linalg.norm(w,axis=1)
    u=w/np.maximum(norm[:,None],1e-15)
    sal=norm*np.linalg.norm(v,axis=1)
    a=(u.T*sal)@u
    a*=d/max(np.trace(a),1e-15)
    if mode=='diag':a=np.diag(np.diag(a))
    return .5*np.eye(d)+.5*a
