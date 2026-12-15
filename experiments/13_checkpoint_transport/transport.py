"""Checkpoint-only residual transport for fixed feature architectures."""
import numpy as np

def interpolation(a,b,t):return (1-t)*a+t*b

def transport(A,R,Q,ridge=.03):
 # Row-wise shared task vectors. Estimate residual operator via regularized dual solve.
 A,R,Q=map(lambda x:np.atleast_2d(np.asarray(x,dtype=float)),(A,R,Q))
 scale=max(np.trace(A@A.T)/len(A),1e-12)
 return (Q@A.T)@np.linalg.solve(A@A.T+ridge*scale*np.eye(len(A)),R)

def features(x,W,b):
 return np.column_stack([np.ones(len(x)),x,np.maximum(x@W+b,0)]) if W.shape[1] else np.column_stack([np.ones(len(x)),x])

def fit_head(z,y,ridge=.01):
 n,d=z.shape;pen=np.eye(d)*ridge*n;pen[0,0]=1e-8
 return np.linalg.solve(z.T@z+pen,z.T@y)
