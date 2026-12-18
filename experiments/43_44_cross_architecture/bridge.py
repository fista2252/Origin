"""Affine stitching, folded head transport, and paired-response regularization."""
import numpy as np

def design(x):return np.column_stack((np.ones(len(x)),x))
def predict(x,w):return design(x)@w
def ridge(x,y,reg=.01):
 a=design(x);p=np.eye(a.shape[1]);p[0,0]=0
 scale=max(np.mean(np.sum(x*x,axis=0))/len(x),1e-8)
 return np.linalg.solve(a.T@a+len(a)*reg*scale*p,a.T@y)
def transport(x,z,w,reg=.01):
 m=ridge(x,z,reg);out=m@w[1:];out[0]+=w[0];return out
def augmented(x,xp,y,yp,reg=.01,weight=1.):
 a=design(np.concatenate([x,xp]));b=np.concatenate([y,yp]);d=design(xp)-design(x);dy=yp-y
 p=np.eye(a.shape[1]);p[0,0]=0;scale=max(np.mean(np.sum(a[:,1:]**2,axis=0))/len(a),1e-8)
 return np.linalg.solve(a.T@a+weight*d.T@d+len(a)*reg*scale*p,a.T@b+weight*d.T@dy)
