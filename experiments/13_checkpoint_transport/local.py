"""Hierarchical spatial residual operator fitted exclusively on checkpoint weights."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from transport import transport
from run import warp

def geom_head(w,angle):
 return np.r_[w[0],warp(np.eye(64),-angle)@w[1:]]

def patches(A):
 return sliding_window_view(np.pad(A[:,1:].reshape(-1,8,8),((0,0),(1,1),(1,1))), (3,3),axis=(1,2)).reshape(len(A),64,9)

def local_transport(A,R,Q,ridge=.1):
 a=patches(A);q=patches(Q);r=R[:,1:];v=a.reshape(-1,9);y=r.ravel();g=v.T@v;scale=max(np.trace(g)/9,1e-12);pooled=np.linalg.solve(g+ridge*scale*np.eye(9),v.T@y)
 at=a.transpose(1,2,0);g=at@a.transpose(1,0,2);s=np.maximum(np.trace(g,axis1=1,axis2=2)/9,1e-12);lam=ridge*s;local=np.linalg.solve(g+lam[:,None,None]*np.eye(9),(np.einsum('pin,np->pi',at,r)+lam[:,None]*pooled)[...,None]).squeeze(-1)
 b=transport(A,R[:,:1],Q,ridge)
 return np.column_stack([b,np.einsum('qpi,pi->qp',q,local)])
