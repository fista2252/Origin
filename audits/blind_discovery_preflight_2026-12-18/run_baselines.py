import json, platform, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, scipy, sklearn
from scipy.special import j0
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

def run_repeat(task, seed):
    rng=np.random.default_rng(seed)
    if task=="bessel":
        xtr=rng.uniform(-8,8,(256,1)); xte=np.linspace(-10,10,2001).reshape(-1,1)
        ytr=j0(xtr[:,0]); yte=j0(xte[:,0])
    elif task=="modular":
        xtr=np.sort(rng.choice(np.arange(0,2048),size=256,replace=False)).reshape(-1,1)
        xte=np.setdiff1d(np.arange(0,2048),xtr[:,0]).reshape(-1,1)
        ytr=((7*xtr[:,0]+3)%11).astype(float); yte=((7*xte[:,0]+3)%11).astype(float)
    elif task=="attention":
        def sample(n):
            q=rng.uniform(-3,3,(n,1)); k=rng.normal(0,1,(n,4)); v=rng.normal(0,1,(n,4))
            return np.concatenate([q,k,v],axis=1)
        xtr=sample(3000); xte=sample(3000)
        def target(x):
            q=x[:,0:1]; k=x[:,1:5]; v=x[:,5:9]
            z=q*k/0.7; z=z-z.max(axis=1,keepdims=True)
            w=np.exp(z); w=w/w.sum(axis=1,keepdims=True)
            return np.sum(w*v,axis=1)
        ytr=target(xtr); yte=target(xte)
    else: raise ValueError(task)
    model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,64),activation="tanh",solver="adam",alpha=1e-5,max_iter=1200,early_stopping=True,validation_fraction=.15,n_iter_no_change=35,random_state=seed))
    start=time.perf_counter(); model.fit(xtr,ytr); pred=model.predict(xte)
    return {"task":task,"seed":seed,"mse":float(mean_squared_error(yte,pred)),"iterations":int(model[-1].n_iter_),"seconds":time.perf_counter()-start}

def main():
    jobs=[(t,s) for t in ("bessel","modular","attention") for s in range(201,206)]
    with ThreadPoolExecutor(max_workers=15) as pool: rows=list(pool.map(lambda a:run_repeat(*a),jobs))
    summary={}
    for task in ("bessel","modular","attention"):
        values=[r["mse"] for r in rows if r["task"]==task]
        summary[task]={"median_test_mse":float(np.median(values)),"min_test_mse":float(np.min(values)),"max_test_mse":float(np.max(values))}
    return {"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,"parallel_workers":15,"total_trials":len(rows),"results":rows,"summary":summary}
if __name__=="__main__": print(json.dumps(main(),indent=2))
