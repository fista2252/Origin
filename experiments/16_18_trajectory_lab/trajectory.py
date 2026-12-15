"""Checkpoint-only quadratic secant reconstruction and neural trajectory forecasts."""
import numpy as np

def checkpoints(z,y,eta,lam,steps,restarts,batch,rng):
    """Return weights only; each restart uses floor(steps/restarts) updates."""
    d,m=z.shape[1],y.shape[1]; G=z.T@z/len(z); B=z.T@y/len(z); paths=[]
    for i in range(restarts):
        w=np.zeros((d,m)) if i==0 else rng.normal(0,.2,(d,m)); p=[w.copy()]
        for _ in range(steps//restarts):
            if batch:
                ids=rng.integers(len(z),size=batch); a=z[ids]; b=y[ids]; grad=a.T@(a@w-b)/len(a)+lam*w
            else: grad=G@w-B+lam*w
            w=w-eta*grad;p.append(w.copy())
        paths.append(np.array(p))
    return paths

def recover(paths,eta,lam,method,rcond):
    """Recover unregularized Gram G from secants of observed updates; no data."""
    ds=[np.diff(p,axis=0) for p in paths]; d=ds[0].shape[1]
    X=np.concatenate([v[:-1].transpose(1,0,2).reshape(d,-1) for v in ds],1)
    Y=np.concatenate([(-np.diff(v,axis=0)/eta-lam*v[:-1]).transpose(1,0,2).reshape(d,-1) for v in ds],1)
    u,s,vt=np.linalg.svd(X,full_matrices=False);k=int((s>s[0]*rcond).sum()) if s[0]>0 else 0;u=u[:,:k]; C=(Y@vt[:k].T)/s[:k] if k else np.zeros((d,0))
    if method=='symmetric':
        G=C@u.T; val,V=np.linalg.eigh((G+G.T)/2);G=(V*np.maximum(val,0))@V.T
    elif method=='nystrom':
        W=u.T@C;val,V=np.linalg.eigh((W+W.T)/2); keep=val>max(1e-10,1e-7*np.max(np.abs(val))) if len(val) else np.zeros(0,bool); K=(C@V[:,keep])/np.sqrt(val[keep]);G=K@K.T
    else:raise ValueError(method)
    # First restart starts at zero. For exact full-batch GD its first update identifies B.
    B=(G+lam*np.eye(d))@paths[0][0]+ds[0][0]/eta
    return G,B,k

def predictor(w,x):
    """Frozen 64->32->32->1 ReLU model, torch row-major weights."""
    p=0
    for i,o in [(64,32),(32,32),(32,1)]:
        A=w[p:p+i*o].reshape(o,i);p+=i*o;b=w[p:p+o];p+=o;x=x@A.T+b
        if o>1:x=np.maximum(x,0)
    return x[:,0]

def increments(history,early):
    return np.diff(history[np.arange(5)*(early//4)],axis=0)

def donor_coefficients(examples,ridge=.01):
    A=np.zeros((4,4));b=np.zeros(4)
    for D,f in examples:
        scale=max(np.sum(D*D),1e-16);A+=D@D.T/scale;b+=D@f/scale
    return np.linalg.solve(A+ridge*len(examples)*np.eye(4),b)

def forecast(history,early,end,method,examples=None):
    D=increments(history,early);w=history[early];h=(end-early)/(early//4)
    if method=='hold':return w.copy()
    if method=='linear':return w+h*D[-1]
    if method=='damped':
        rho=np.clip(D[-1]@D[-2]/max(D[-2]@D[-2],1e-16),0,1);return w+D[-1]*sum(rho**i for i in range(1,int(h)+1))
    if method=='ar':
        a=D[:-1];b=D[1:];gram=a@a.T;M=np.linalg.solve(gram+.05*max(np.trace(gram)/len(gram),1e-12)*np.eye(3),a);v=D[-1];delta=np.zeros_like(v)
        for _ in range(int(h)):
            vn=b.T@(M@v);limit=np.linalg.norm(v)*1.05;v=vn*min(1,limit/max(np.linalg.norm(vn),1e-12));delta+=v
        return w+delta
    if examples is None:raise ValueError('donor examples required')
    return w+donor_coefficients(examples)@D
