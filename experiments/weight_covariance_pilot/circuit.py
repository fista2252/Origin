"""Exact zero-bias ReLU Gaussian kernel and shallow convolution unrolling."""
import numpy as np
from scipy.linalg import solve

def relu_gram(w):
    n=np.linalg.norm(w,axis=1); d=n[:,None]*n[None,:]; cos=np.clip((w@w.T)/np.maximum(d,1e-300),-1,1); a=np.arccos(cos)
    return d*(np.sin(a)+(np.pi-a)*cos)/(2*np.pi)

def compile_cnn(conv,head):
    k=conv.weight.detach().cpu().numpy()[:,0]; h=head.weight.detach().cpu().numpy(); b=head.bias.detach().cpu().numpy(); n=len(k)
    w=np.zeros((n*64,64),dtype=k.dtype); v=np.zeros((n*64,len(b)),dtype=k.dtype)
    for c in range(n):
        for i in range(8):
            for j in range(8):
                p=c*64+i*8+j
                for di in range(3):
                    for dj in range(3):
                        a,z=i+di-1,j+dj-1
                        if 0<=a<8 and 0<=z<8:w[p,a*8+z]=k[c,di,dj]
                v[p]=h[:,c*16+(i//2)*4+j//2]/4
    return w,v,b

def fit_subset(g,v,s):
    s=np.asarray(s,dtype=int); a=g[np.ix_(s,s)]; lam=1e-8*max(float(np.trace(a))/len(s),1e-12)
    return solve(a+lam*np.eye(len(s)),g[s]@v,assume_a='pos')

def choose(g,v,k):
    """Greedy orthogonal pursuit using exact conditional variance reduction."""
    target=g@v; rem=target.copy(); diag=np.diag(g).copy(); s=[]; L=np.zeros((len(g),k))
    for j in range(k):
        score=np.sum(rem**2,axis=1)/np.maximum(diag,1e-15); score[diag<1e-12]=-np.inf; score[s]=-np.inf
        i=int(np.argmax(score))
        if diag[i]<1e-12:break
        s.append(i);a=(g[:,i]-L[:,:j]@L[i,:j])/np.sqrt(diag[i]); L[:,j]=a; rem-=a[:,None]*(rem[i]/np.sqrt(diag[i])); diag=np.maximum(diag-a*a,0)
    return np.array(s)
