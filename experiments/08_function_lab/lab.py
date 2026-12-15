"""Exact bounded scalar-input ReLU function calculus and finite-library probing."""
import numpy as np

class Spline:
    def __init__(self,x,y):
        x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
        if len(x)<2 or len(x)!=len(y) or not np.all(np.diff(x)>0):raise ValueError('invalid knots')
        slopes=np.diff(y)/np.diff(x)
        keep=np.r_[True,~np.isclose(slopes[1:],slopes[:-1],rtol=1e-10,atol=1e-10),True]
        self.x=x[keep];self.y=y[keep]
    def __call__(self,x):
        x=np.asarray(x)
        if np.any(x<self.x[0]-1e-8) or np.any(x>self.x[-1]+1e-8):raise ValueError('outside domain')
        return np.interp(x,self.x,self.y)
    def relu(self):
        x,y=self.x,self.y
        i=np.where((y[:-1]*y[1:])<0)[0]
        roots=x[i]-y[i]*(x[i+1]-x[i])/(y[i+1]-y[i])
        u=np.unique(np.r_[x,roots]);return Spline(u,np.maximum(self(u),0))

def combine(splines,w,b=0):
    x=np.unique(np.concatenate([s.x for s in splines]));return Spline(x,np.asarray(w)@np.array([s(x) for s in splines])+b)

def forward(layers,x):
    h=np.asarray(x,dtype=float).reshape(-1,1)
    for i,(w,b) in enumerate(layers):
        h=h@w.T+b
        if i<len(layers)-1:h=np.maximum(h,0)
    return h[:,0]

def extract(layers,lo=-1.,hi=1.):
    h=[Spline([lo,hi],[lo,hi])]
    for i,(w,b) in enumerate(layers):
        h=[combine(h,row,bias) for row,bias in zip(w,b)]
        if i<len(layers)-1:h=[s.relu() for s in h]
    if len(h)!=1:raise ValueError('scalar output only')
    return h[0]

def compose(g,f):
    # Find all preimages of interior breakpoints of g in each affine segment of f.
    x=list(f.x)
    for a,b,u,v in zip(f.x[:-1],f.x[1:],f.y[:-1],f.y[1:]):
        if u==v:continue
        knots=g.x[1:-1];knots=knots[(knots>min(u,v))&(knots<max(u,v))]
        x.extend(a+(knots-u)*(b-a)/(v-u))
    x=np.unique(x);return Spline(x,g(f(x)))

def compile_net(s):
    slopes=np.diff(s.y)/np.diff(s.x)
    # First hinge at left endpoint realizes linear term over bounded domain.
    return [(np.ones((len(slopes),1)),-s.x[:-1].copy()),(np.r_[slopes[0],np.diff(slopes)][None,:],np.array([s.y[0]]))]

def product_approx(f,g,extra):
    x=np.unique(np.r_[f.x,g.x])
    for _ in range(extra):
        m=(x[:-1]+x[1:])/2
        # Product is quadratic on each interval; midpoint chord error is maximum.
        err=abs(f(m)*g(m)-(f(x[:-1])*g(x[:-1])+f(x[1:])*g(x[1:]))/2)
        x=np.insert(x,np.argmax(err)+1,m[np.argmax(err)])
    return Spline(x,f(x)*g(x))

def active_identify(preds,target,budget,order=None):
    # Uniform prior over candidates; exact noiseless observations, tolerance for rounding.
    live=np.arange(len(preds));queries=[]
    for j in range(budget):
        if len(live)==1:break
        if order is None:
            scores=np.var(preds[live],axis=0);scores[queries]=-1
            q=int(np.argmax(scores))
        else:q=int(order[j])
        queries.append(q)
        live=live[np.isclose(preds[live,q],target[q],atol=1e-8,rtol=1e-8)]
        if not len(live):return -1,queries
    return (int(live[0]) if len(live)==1 else -1),queries
