import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import json, time
import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

def relu_gram(w):
    n=np.linalg.norm(w,axis=1); d=n[:,None]*n[None,:]
    cos=np.clip((w@w.T)/np.maximum(d,1e-300),-1,1); a=np.arccos(cos)
    return d*(np.sin(a)+(np.pi-a)*cos)/(2*np.pi)

def choose(g,v,k):
    target=g@v; rem=target.copy(); diag=np.diag(g).copy(); chosen=[]
    L=np.zeros((len(g),k))
    for j in range(k):
        score=np.sum(rem**2,axis=1)/np.maximum(diag,1e-15)
        score[diag<1e-12]=-np.inf
        if chosen: score[chosen]=-np.inf
        i=int(np.argmax(score))
        if diag[i]<1e-12: break
        chosen.append(i)
        a=(g[:,i]-L[:,:j]@L[i,:j])/np.sqrt(diag[i])
        L[:,j]=a; rem-=a[:,None]*(rem[i]/np.sqrt(diag[i]))
        diag=np.maximum(diag-a*a,0)
    return np.asarray(chosen,dtype=int)

def fit_subset(g,v,s):
    a=g[np.ix_(s,s)]
    lam=1e-8*max(float(np.trace(a))/len(s),1e-12)
    return np.linalg.solve(a+lam*np.eye(len(s)),g[np.ix_(s,range(g.shape[1]))]@v)

def run():
    torch.set_num_threads(1)
    X,y=load_breast_cancer(return_X_y=True)
    tr,te=train_test_split(np.arange(len(y)),test_size=.30,random_state=6201,stratify=y)
    scaler=StandardScaler().fit(X[tr])
    Xtr=scaler.transform(X[tr]).astype(np.float32)
    Xte=scaler.transform(X[te]).astype(np.float32)
    yt=y[tr]; yte=y[te]
    rows=[]; teacher_rows=[]
    for seed in (6101,6107,6113):
        torch.manual_seed(seed)
        model=torch.nn.Sequential(torch.nn.Linear(30,64,bias=False),torch.nn.ReLU(),torch.nn.Linear(64,2,bias=True))
        opt=torch.optim.Adam(model.parameters(),lr=.01)
        xt=torch.tensor(Xtr); yy=torch.tensor(yt,dtype=torch.long)
        start=time.perf_counter()
        for _ in range(250):
            opt.zero_grad(); loss=torch.nn.functional.cross_entropy(model(xt),yy)
            loss.backward(); opt.step()
        train_s=time.perf_counter()-start
        model.eval()
        with torch.no_grad():
            teacher=model(torch.tensor(Xte)).numpy()
            train_logits=model(xt).numpy()
        W=model[0].weight.detach().numpy().astype(np.float64)
        V=model[2].weight.detach().numpy().T.astype(np.float64)
        b=model[2].bias.detach().numpy().astype(np.float64)
        q=np.maximum(Xte.astype(np.float64)@W.T,0)
        teacher_acc=balanced_accuracy_score(yte,teacher.argmax(1))
        G=relu_gram(W)
        denom=max(float(np.mean((teacher-teacher.mean(0))**2)),1e-12)
        rng=np.random.default_rng(seed+10000)
        ci=rng.choice(len(Xtr),size=128,replace=False)
        C=np.maximum(Xtr[ci].astype(np.float64)@W.T,0)
        Gc=C.T@C/len(C)
        teacher_rows.append({"seed":seed,"teacher_bal_acc":teacher_acc,"teacher_train_s":train_s})
        for k in (16,32):
            methods=[]
            for method,g in (("analytic_gaussian",G),("unlabeled_calibration",Gc)):
                s=choose(g,V,k); coef=fit_subset(g,V,s)
                methods.append((method,s,coef))
            mag=np.linalg.norm(W,axis=1)*np.linalg.norm(V,axis=1)
            s=np.argsort(mag)[-k:]
            methods.append(("magnitude_mask",s,V[s]))
            methods.append(("magnitude_gaussian_refit",s,fit_subset(G,V,s)))
            for method,s,coef in methods:
                pred=q[:,s]@coef+b
                rows.append({"seed":seed,"k":k,"method":method,
                    "teacher_bal_acc":teacher_acc,
                    "student_bal_acc":balanced_accuracy_score(yte,pred.argmax(1)),
                    "logit_nmse":float(np.mean((pred-teacher)**2)/denom),
                    "selected_units":len(s),"teacher_train_s":train_s,
                    "calibration_n":128 if method=="unlabeled_calibration" else 0})
    return {"environment":{"torch":torch.__version__,"numpy":np.__version__},
            "split":{"test_size":.30,"random_state":6201},
            "teacher_seeds":teacher_rows,"rows":rows}

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
