import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import csv,json,time,hashlib
from pathlib import Path
import numpy as np, torch
from sklearn.datasets import load_digits,load_breast_cancer,load_diabetes
from sklearn.model_selection import train_test_split
from trajectory import checkpoints,recover,predictor,increments,forecast
P=Path(__file__).resolve().parent
NAMES=('digits','cancer','diabetes')
def dataset(name,seed,binary=False):
    d=dict(digits=load_digits,cancer=load_breast_cancer,diabetes=load_diabetes)[name]();x=d.data.astype(float);y=d.target;reg=name=='diabetes'
    if binary and name=='digits':y=y%2
    a,b=train_test_split(np.arange(len(x)),test_size=.3,random_state=seed,stratify=None if reg else y)
    mu=x[a].mean(0);sd=np.maximum(x[a].std(0),1e-8);x=np.clip((x-mu)/sd,-8,8)
    if reg:y=((y-y[a].mean())/y[a].std())[:,None]
    elif binary:y=(2*y-1.)[:,None]
    else:y=np.eye(int(y.max())+1)[y]
    if binary:x=np.pad(x,((0,0),(0,64-x.shape[1])))
    return x[a],y[a],x[b],y[b],reg

def metric(y,p,reg):
    if reg:return float(np.mean((y-p)**2)/max(np.var(y),1e-12))
    if y.shape[1]==1: lab=y[:,0]>0;pred=p[:,0]>0
    else:lab=y.argmax(1);pred=p.argmax(1)
    return float(np.mean([np.mean(pred[lab==k]==k) for k in np.unique(lab)]))

def write(name,rows):
    with (P/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def inversion():
    rows=[];rec=[];start=time.perf_counter()
    for name in NAMES:
        for seed in (8201,8207,8213):
            x,y,xq,yq,reg=dataset(name,seed);torch.manual_seed(seed);h=torch.nn.Linear(x.shape[1],32);o=torch.nn.Linear(32,y.shape[1]);opt=torch.optim.Adam([*h.parameters(),*o.parameters()],lr=.01);xx=torch.tensor(x,dtype=torch.float32);yy=torch.tensor(y,dtype=torch.float32)
            for _ in range(120):
                opt.zero_grad();p=o(torch.relu(h(xx)));loss=(p-yy).square().mean() if reg else torch.nn.functional.cross_entropy(p,yy.argmax(1));loss.backward();opt.step()
            a=h.weight.detach().numpy().astype(float);c=h.bias.detach().numpy().astype(float);z=np.maximum(x@a.T+c,0);zq=np.maximum(xq@a.T+c,0);mu=z.mean(0);sd=np.maximum(z.std(0),1e-4);z=np.c_[(z-mu)/sd,np.ones(len(z))];zq=np.c_[(zq-mu)/sd,np.ones(len(zq))];G=z.T@z/len(z);B=z.T@y/len(z);eta=.5/(np.linalg.eigvalsh(G).max()+.1);perm=np.random.default_rng(seed).permutation(32)
            for steps in (16,32,64,128):
                for restarts,batch in ((1,0),(4,0),(1,64),(4,64)):
                    t=time.perf_counter();paths=checkpoints(z,y,eta,.1,steps,restarts,batch,np.random.default_rng([seed,steps,restarts,batch]));acq=(time.perf_counter()-t)*1e3
                    for precision,rcond in [('float64',1e-10),('float32',1e-5)]:
                        pp=[v.astype(precision).astype(float) for v in paths]
                        for method in ('symmetric','nystrom'):
                            t=time.perf_counter();g,b,rank=recover(pp,eta,.1,method,rcond);fit=(time.perf_counter()-t)*1e3;ge=float(np.linalg.norm(g-G)/np.linalg.norm(G));common=dict(dataset=name,seed=seed,steps=steps,restarts=restarts,batch=batch,precision=precision,method=method,rank=rank,gram_error=ge);rec.append(dict(**common,acquisition_ms=acq,recovery_ms=fit))
                            for units in (8,16,24):
                                ids=np.r_[perm[:units],32];q=zq[:,ids]
                                for lam in (.03,.3):
                                    ref=np.linalg.solve(G[np.ix_(ids,ids)]+lam*np.eye(len(ids)),B[ids]);r=q@ref;t=time.perf_counter();w=np.linalg.solve(g[np.ix_(ids,ids)]+lam*np.eye(len(ids)),b[ids]);build=(time.perf_counter()-t)*1e3;pred=q@w;masked=q@pp[0][-1,ids];err=lambda v:float(np.mean((v-r)**2)/max(np.mean(r*r),1e-12));rows.append(dict(**common,units=units,lam=lam,relative_prediction_mse=err(pred),masked_mse=err(masked),score=metric(yq,pred,reg),reference_score=metric(yq,r,reg),masked_score=metric(yq,masked,reg),build_ms=build))
            print('inversion',name,seed,flush=True)
    write('inversion.csv',rows);write('recovery.csv',rec);print('inversion seconds',time.perf_counter()-start,flush=True)

def train_path(name,seed,batch):
    x,y,xq,yq,reg=dataset(name,seed,True);torch.manual_seed(seed);m=torch.nn.Sequential(torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,32),torch.nn.ReLU(),torch.nn.Linear(32,1));opt=torch.optim.Adam(m.parameters(),lr=.005);xx=torch.tensor(x,dtype=torch.float32);yy=torch.tensor(y,dtype=torch.float32);r=np.random.default_rng(seed+batch);history=[];times=[];t=time.perf_counter()
    for step in range(321):
        history.append(torch.nn.utils.parameters_to_vector(m.parameters()).detach().numpy().astype(float));times.append(time.perf_counter()-t)
        if step==320:break
        ids=r.integers(len(x),size=batch) if batch else slice(None);opt.zero_grad();loss=(m(xx[ids])-yy[ids]).square().mean();loss.backward();opt.step()
    # Validate NumPy inference parameter ordering against actual torch model.
    np.testing.assert_allclose(predictor(history[-1],xq),m(torch.tensor(xq,dtype=torch.float32)).detach().numpy()[:,0],atol=2e-5,rtol=2e-5)
    return np.array(history),xq,yq,reg,np.array(times)

def prediction():
    seeds=(9201,9207,9213,9219);rows=[];exports=[];start=time.perf_counter()
    for batch in (0,64):
        bank={(name,seed):train_path(name,seed,batch) for name in NAMES for seed in seeds}
        for name in NAMES:
            for seed in seeds:
                hist,x,y,reg,times=bank[name,seed];other=[n for n in NAMES if n!=name];same=[(name,s) for s in seeds if s!=seed];mixed=[same[0],(other[0],seeds[0]),(other[1],seeds[0])];foreign=[(other[0],seeds[0]),(other[0],seeds[1]),(other[1],seeds[0])]
                for early in (40,80):
                    for factor in (2,4):
                        end=early*factor;ref=predictor(hist[end],x);r=np.random.default_rng([seed,batch,early,end]);banks={'homogeneous':same,'mixed':mixed,'foreign':foreign,'shuffled':mixed}
                        for method in ('hold','linear','damped','ar','homogeneous','mixed','foreign','shuffled','continuation'):
                            t=time.perf_counter()
                            if method=='continuation':w=hist[end];ms=(times[end]-times[early])*1e3
                            else:
                                examples=None
                                if method in banks:
                                    examples=[]
                                    for key in banks[method]:
                                        h=bank[key][0];f=h[end]-h[early];examples.append((increments(h,early),f[r.permutation(len(f))] if method=='shuffled' else f))
                                # Supply only the early history to forecast.
                                w=forecast(hist[:early+1],early,end,method,examples);ms=(time.perf_counter()-t)*1e3
                            p=predictor(w,x);loss=float(np.mean((p-y[:,0])**2)/max(np.var(y),1e-12));rows.append(dict(dataset=name,seed=seed,batch=batch,early=early,end=end,method=method,nmse=loss,score=metric(y,p[:,None],reg),relative_prediction_mse=float(np.mean((p-ref)**2)/max(np.mean(ref*ref),1e-12)),construction_ms=ms,early_training_ms=times[early]*1e3))
                            if method=='mixed' and seed==seeds[0] and not batch and early==80 and end==160:
                                f=P/f'export_{name}.npz';np.savez_compressed(f,weights=w);np.savez_compressed(P/f'probe_{name}.npz',x=x,pred=p,y=y);exports.append(dict(dataset=name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),parameters=len(w)))
        print('forecast batch',batch,'complete',flush=True)
    write('forecast.csv',rows);(P/'exports.json').write_text(json.dumps(exports,indent=2)+'\n');print('forecast seconds',time.perf_counter()-start,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);inversion();prediction()
