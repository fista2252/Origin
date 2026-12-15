"""Exploratory weight-space composer using exact ReLU function inner products."""
from dataclasses import dataclass
import numpy as np
@dataclass
class Net:
    w: np.ndarray
    b: np.ndarray
    a: np.ndarray
    c: float
    def __call__(self,x):
        return np.maximum(np.asarray(x)[...,None]*self.w+self.b,0)@self.a+self.c
    def knots(self):
        nz=self.w!=0
        return -self.b[nz]/self.w[nz]
def inner(n,m):
    k=np.concatenate((n.knots(),m.knots()))
    k=np.unique(np.r_[-1.,k[(k>-1)&(k<1)],1.])
    f,g=n(k),m(k)
    return float(np.sum(np.diff(k)*(2*f[:-1]*g[:-1]+f[:-1]*g[1:]+f[1:]*g[:-1]+2*f[1:]*g[1:])/6))
def combine(nets,coef):
    return Net(np.concatenate([n.w for n in nets]),np.concatenate([n.b for n in nets]),np.concatenate([n.a*c for n,c in zip(nets,coef)]),float(sum(n.c*c for n,c in zip(nets,coef))))
def fit_mixer(dictionary,source_nets,descriptors):
    gram=np.array([[inner(n,m) for m in dictionary] for n in dictionary])
    cross=np.array([[inner(n,m) for n in dictionary] for m in source_nets])
    ridge=1e-8*max(np.trace(gram)/len(gram),1e-12)
    coef=np.linalg.solve(gram+ridge*np.eye(len(gram)),cross.T).T
    return np.linalg.lstsq(descriptors,coef,rcond=1e-10)[0]
