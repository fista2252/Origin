"""Active full-batch one-step checkpoint probes. Known quadratic objective only."""
import numpy as np

def probe(z,y,eta,lam,calls,design,batch,rng):
    d,m=z.shape[1],y.shape[1];G=z.T@z/len(z);B=z.T@y/len(z)
    if design=='orthogonal':Q=np.linalg.qr(rng.normal(size=(d,d)))[0]
    elif design=='coordinate':Q=np.eye(d)[:,rng.permutation(d)]
    elif design=='random':Q=None
    else:raise ValueError(design)
    out=[]
    for i in range(calls):
        w=np.zeros((d,m))
        if i:
            for j in range(m):
                k=(i-1)*m+j
                if Q is None:
                    v=rng.normal(size=d);w[:,j]=v/np.linalg.norm(v)
                elif k<d:w[:,j]=Q[:,k]
        if batch:
            ids=rng.integers(len(z),size=batch);a=z[ids];b=y[ids];grad=a.T@(a@w-b)/len(a)+lam*w
        else:grad=G@w-B+lam*w
        out.append((w,w-eta*grad))
    return np.array(out)

def identify(pairs,eta,lam,rcond):
    w,v=pairs[:,0],pairs[:,1];b=(v[0]-w[0])/eta;d=w.shape[1];X=w[1:].transpose(1,0,2).reshape(d,-1);Y=((w[1:]-v[1:])/eta+b-lam*w[1:]).transpose(1,0,2).reshape(d,-1)
    u,s,vt=np.linalg.svd(X,full_matrices=False);k=int((s>s[0]*rcond).sum()) if len(s) and s[0]>0 else 0;u=u[:,:k];C=(Y@vt[:k].T)/s[:k];M=u.T@C;val,V=np.linalg.eigh((M+M.T)/2);keep=val>max(1e-10,1e-7*np.max(np.abs(val))) if len(val) else np.zeros(0,bool);K=(C@V[:,keep])/np.sqrt(val[keep]);return K@K.T,b,k
