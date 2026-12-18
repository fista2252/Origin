import numpy as np

def recover(q,y):
    # Nyström PSD approximation, retaining positive eigenvalues of the small block.
    m=(q.T@y+y.T@q)/2
    s,v=np.linalg.eigh(m); keep=s>max(1e-12,1e-10*np.max(np.abs(s)))
    k=(y@v[:,keep])/np.sqrt(s[keep]);return k@k.T

def forward(x,m):
    w,b,v,c=m;return np.maximum(x@w+b,0)@v+c

def canon(m):
    w,b,v,c=m;norm=np.maximum(np.sqrt((w*w).sum(0)+b*b),1e-12);w=w/norm;b=b/norm;v=v*norm[:,None];p=np.lexsort(np.vstack([b,w]));return w[:,p],b[p],v[p],c.copy()

def expand(m,width):
    w,b,v,c=m;ids=np.arange(width)%len(b);n=np.bincount(ids,minlength=len(b));return w[:,ids],b[ids],v[ids]/n[ids,None],c.copy()

def circular_interp(a,v,t):
    order=np.argsort(a);a=a[order];v=v[order];a=np.r_[a,a[0]+2*np.pi];v=np.concatenate([v,v[:1]],0);t=(t-a[0])%(2*np.pi)+a[0];i=min(np.searchsorted(a,t,side='right')-1,len(a)-2);k=(t-a[i])/(a[i+1]-a[i]);return (1-k)*v[i]+k*v[i+1]
