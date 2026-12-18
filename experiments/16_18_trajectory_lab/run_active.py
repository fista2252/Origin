import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import time,csv
from pathlib import Path
import numpy as np, torch
from run import dataset, metric,write,NAMES
from active import probe,identify
P=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];rec=[];start=time.perf_counter()
    for name in NAMES:
        for seed in (8301,8307,8313):
            x,y,xq,yq,reg=dataset(name,seed);torch.manual_seed(seed);h=torch.nn.Linear(x.shape[1],32);o=torch.nn.Linear(32,y.shape[1]);opt=torch.optim.Adam([*h.parameters(),*o.parameters()],lr=.01);xx=torch.tensor(x,dtype=torch.float32);yy=torch.tensor(y,dtype=torch.float32)
            for _ in range(120):
                opt.zero_grad();p=o(torch.relu(h(xx)));loss=(p-yy).square().mean() if reg else torch.nn.functional.cross_entropy(p,yy.argmax(1));loss.backward();opt.step()
            a=h.weight.detach().numpy().astype(float);c=h.bias.detach().numpy().astype(float);z=np.maximum(x@a.T+c,0);zq=np.maximum(xq@a.T+c,0);mu=z.mean(0);sd=np.maximum(z.std(0),1e-4);z=np.c_[(z-mu)/sd,np.ones(len(z))];zq=np.c_[(zq-mu)/sd,np.ones(len(zq))];G=z.T@z/len(z);B=z.T@y/len(z);eta=.5/(np.linalg.eigvalsh(G).max()+.1);perm=np.random.default_rng(seed).permutation(32)
            for calls in (2,4,8,16,34):
                for design in ('random','orthogonal','coordinate'):
                    for batch in (0,64):
                        t=time.perf_counter();p=probe(z,y,eta,.1,calls,design,batch,np.random.default_rng([seed,calls,batch]));acq=(time.perf_counter()-t)*1e3
                        for precision,rcond in [('float64',1e-10),('float32',1e-5)]:
                            pp=p.astype(precision);t=time.perf_counter();g,b,rank=identify(pp.astype(float),eta,.1,rcond);ms=(time.perf_counter()-t)*1e3;ge=float(np.linalg.norm(g-G)/np.linalg.norm(G));common=dict(dataset=name,seed=seed,calls=calls,design=design,batch=batch,precision=precision,rank=rank,gram_error=ge);rec.append(dict(**common,acquisition_ms=acq,recovery_ms=ms,stored_bytes=pp.nbytes,statistics_bytes=(G.size+B.size)*pp.itemsize))
                            for units in (8,16,24):
                                ids=np.r_[perm[:units],32];q=zq[:,ids]
                                for lam in (.03,.3):
                                    ref=np.linalg.solve(G[np.ix_(ids,ids)]+lam*np.eye(len(ids)),B[ids]);r=q@ref;w=np.linalg.solve(g[np.ix_(ids,ids)]+lam*np.eye(len(ids)),b[ids]);pred=q@w;err=float(np.mean((pred-r)**2)/max(np.mean(r*r),1e-12));rows.append(dict(**common,units=units,lam=lam,relative_prediction_mse=err,score=metric(yq,pred,reg),reference_score=metric(yq,r,reg)))
            print('active',name,seed,flush=True)
    write('active_results.csv',rows);write('active_recovery.csv',rec);print('seconds',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
