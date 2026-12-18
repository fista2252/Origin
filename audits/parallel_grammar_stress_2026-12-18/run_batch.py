import json, time, itertools, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, scipy
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TASKS = {
    "poly_interaction": lambda X: 1.2*X[:,0] - 0.7*X[:,1] + 1.8*X[:,0]*X[:,1] + 0.4*X[:,0]**2,
    "cubic_cross": lambda X: 0.8*X[:,0]**3 - 1.1*X[:,1]**2 + 0.9*X[:,0]*X[:,1]**2,
    "radial_gaussian": lambda X: 1.4*np.exp(-2.5*(X[:,0]**2+X[:,1]**2)) - 0.2,
    "periodic_mix": lambda X: np.sin(2.1*X[:,0]) + 0.6*np.cos(3.2*X[:,1]) + 0.25*np.sin(X[:,0]+X[:,1]),
    "rational_surface": lambda X: (X[:,0]+0.3*X[:,1])/(1.2+X[:,0]**2+0.7*X[:,1]**2),
    "piecewise_relu": lambda X: 1.1*np.maximum(0, X[:,0]-0.15) - 0.8*np.maximum(0, -X[:,1]-0.1) + 0.2*X[:,0],
    "absolute_surface": lambda X: np.abs(X[:,0]-0.25) + 0.7*np.abs(X[:,1]+0.2),
    "multiplicative_wave": lambda X: np.sin(2.4*X[:,0])*np.cos(1.7*X[:,1]) + 0.15*X[:,0]*X[:,1],
}

def feature_bank(X):
    x, y = X[:,0], X[:,1]
    return {
        "x": x, "y": y, "x2": x*x, "y2": y*y, "x3": x*x*x, "y3": y*y*y,
        "xy": x*y, "x2y": x*x*y, "xy2": x*y*y,
        "sinx": np.sin(x), "cosx": np.cos(x), "siny": np.sin(y), "cosy": np.cos(y),
        "sin2x": np.sin(2*x), "cos2y": np.cos(2*y),
        "absx": np.abs(x), "absy": np.abs(y),
        "relu_x": np.maximum(0,x), "relu_my": np.maximum(0,-y),
        "gauss": np.exp(-(x*x+y*y)), "invquad": 1/(1+x*x+y*y),
        "tanhx": np.tanh(x), "tanhy": np.tanh(y),
    }

def fit_linear(A,y):
    return np.linalg.lstsq(A,y,rcond=None)[0]

def mse(y,p):
    return float(np.mean((y-p)**2))

def score_features(Xtr,ytr,Xv,yv,names):
    Btr=feature_bank(Xtr); Bv=feature_bank(Xv)
    A=np.column_stack([np.ones(len(Xtr))]+[Btr[n] for n in names])
    Av=np.column_stack([np.ones(len(Xv))]+[Bv[n] for n in names])
    w=fit_linear(A,ytr)
    return mse(yv,Av@w),w

def math_search(Xtr,ytr,Xv,yv):
    names=list(feature_bank(Xtr))
    candidates=[()] + [(n,) for n in names] + list(itertools.combinations(names,2))
    candidates += [("x","y","xy"),("x","x2","x3"),("y","y2","y3"),("gauss","x","y")]
    best=None
    for cand in candidates:
        e,w=score_features(Xtr,ytr,Xv,yv,cand)
        obj=e+1e-8*len(cand)
        if best is None or obj<best[0]: best=(obj,e,cand,w)
    return best[2],best[3],{"validation_mse":best[1],"candidate_count":len(candidates)}

def behavioural_search(Xtr,ytr,Xv,yv,seed,oracle):
    rng=np.random.default_rng(seed+9000)
    Q=rng.uniform(-1,1,(64,2)); Y=oracle(Q)
    Qf=Q.copy(); Qf[:,0]*=-1; Yf=oracle(Qf)
    Ys=oracle(Q[:,::-1])
    even=float(np.mean((Y-Yf)**2)); swap=float(np.mean((Y-Ys)**2))
    bank=feature_bank(Xtr); y0=ytr-ytr.mean(); ranked=[]
    for n,v in bank.items():
        corr=abs(np.corrcoef(v,y0)[0,1]) if np.std(v)>1e-12 else 0
        penalty=2.0 if even<1e-8 and n in ("x","x3","xy","sinx","sin2x","relu_x") else 0.0
        ranked.append((corr-penalty,n))
    ranked.sort(reverse=True); chosen=[n for _,n in ranked[:5]]
    A=np.column_stack([np.ones(len(Xtr))]+[bank[n] for n in chosen])
    w=fit_linear(A,ytr); resid=ytr-A@w
    remaining=[n for n in bank if n not in chosen]
    if remaining:
        extra=max(remaining,key=lambda n:abs(np.corrcoef(bank[n],resid)[0,1]) if np.std(bank[n])>1e-12 and np.std(resid)>1e-12 else 0)
        chosen.append(extra)
    e,w=score_features(Xtr,ytr,Xv,yv,chosen)
    return chosen,w,{"validation_mse":e,"even_x_probe_mse":even,"swap_probe_mse":swap}

def mdl_search(Xtr,ytr,Xv,yv):
    bank=feature_bank(Xtr); names=list(bank); selected=[]; n=len(ytr)
    for _ in range(6):
        best=None
        for name in names:
            if name in selected: continue
            trial=selected+[name]
            A=np.column_stack([np.ones(n)]+[bank[k] for k in trial])
            w=fit_linear(A,ytr); rss=max(float(np.sum((ytr-A@w)**2)),1e-15)
            bic=n*np.log(rss/n)+(len(trial)+1)*np.log(n)
            if best is None or bic<best[0]: best=(bic,name)
        if best is None: break
        selected.append(best[1])
        A=np.column_stack([np.ones(n)]+[bank[k] for k in selected])
        w=fit_linear(A,ytr); rss=max(float(np.sum((ytr-A@w)**2)),1e-15)
        bic=n*np.log(rss/n)+(len(selected)+1)*np.log(n)
        if len(selected)>1 and bic>prev_bic:
            selected.pop(); break
        prev_bic=bic
    e,w=score_features(Xtr,ytr,Xv,yv,selected)
    return selected,w,{"validation_mse":e}

def run_one(task,method,seed):
    rng=np.random.default_rng(seed); target=TASKS[task]
    def oracle(Q): return target(np.asarray(Q))
    X=rng.uniform(-1,1,(120,2)); y=oracle(X)
    V=rng.uniform(-1,1,(40,2)); vy=oracle(V)
    T=rng.uniform(-1,1,(1200,2)); ty=oracle(T)
    E=rng.uniform(-1.5,1.5,(1200,2)); ey=oracle(E)
    start=time.perf_counter()
    if method=="math_search": names,w,diag=math_search(X,y,V,vy)
    elif method=="behavioural": names,w,diag=behavioural_search(X,y,V,vy,seed,oracle)
    else: names,w,diag=mdl_search(X,y,V,vy)
    elapsed=time.perf_counter()-start
    def pred(Z):
        B=feature_bank(Z)
        return w[0]+sum(w[i+1]*B[n] for i,n in enumerate(names))
    return {"task":task,"method":method,"seed":seed,"actual_queries":224 if method=="behavioural" else 160,
            "selected":list(names),"trainable_coefficients":len(names)+1,
            "test_mse":mse(ty,pred(T)),"extrapolation_mse":mse(ey,pred(E)),
            "elapsed_seconds":elapsed,"diagnostics":diag}

def run_mlp(task,seed):
    rng=np.random.default_rng(seed); target=TASKS[task]
    X=rng.uniform(-1,1,(120,2)); y=target(X)
    Xv=rng.uniform(-1,1,(40,2)); yv=target(Xv)  # reserved validation query budget, not used for MLP fitting
    T=rng.uniform(-1,1,(1200,2)); ty=target(T)
    E=rng.uniform(-1.5,1.5,(1200,2)); ey=target(E)
    model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,64),activation="tanh",
        solver="adam",alpha=1e-5,max_iter=700,early_stopping=True,validation_fraction=.15,
        n_iter_no_change=30,random_state=seed))
    start=time.perf_counter(); model.fit(X,y); elapsed=time.perf_counter()-start
    return {"task":task,"method":"mlp_baseline","seed":seed,"actual_queries":160,
            "test_mse":mse(ty,model.predict(T)),"extrapolation_mse":mse(ey,model.predict(E)),
            "iterations":int(model[-1].n_iter_),"elapsed_seconds":elapsed,
            "trainable_coefficients":sum(v.size for v in model[-1].coefs_)+sum(v.size for v in model[-1].intercepts_)}

def main():
    jobs=[(t,m,s) for t in TASKS for m in ("math_search","behavioural","mdl") for s in (31,47)]
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=24) as pool:
        discovery=[f.result() for f in as_completed([pool.submit(run_one,*j) for j in jobs])]
    with ThreadPoolExecutor(max_workers=16) as pool:
        mlp=[f.result() for f in [pool.submit(run_mlp,t,s) for t in TASKS for s in (31,47)]]
    rows=discovery+mlp
    for r in rows:
        rng=np.random.default_rng(900+r["seed"]); fn=TASKS[r["task"]]
        X=rng.uniform(-1,1,(5000,2)); E=rng.uniform(-1.5,1.5,(5000,2))
        r["test_nmse"]=r["test_mse"]/max(float(np.var(fn(X))),1e-12)
        r["extrapolation_nmse"]=r["extrapolation_mse"]/max(float(np.var(fn(E))),1e-12)
    with open("results.json","w") as f:
        json.dump({"python":sys.version.split()[0],"numpy":np.__version__,"scipy":scipy.__version__,
                   "trial_count":len(rows),"results":rows},f,indent=2,sort_keys=True)
    print(json.dumps({"trial_count":len(rows),"elapsed_seconds":time.perf_counter()-start}))
if __name__=="__main__": main()
