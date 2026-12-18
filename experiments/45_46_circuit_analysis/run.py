import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import csv,time,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from circuit import relu_gram,compile_cnn,choose,fit_subset
P=Path(__file__).resolve().parent
class CNN(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(1,6,3,padding=1,bias=False);self.head=nn.Linear(96,10)
    def forward(self,x):return self.head(nn.functional.avg_pool2d(self.conv(x.reshape(-1,1,8,8)).relu(),2).flatten(1))
class MLP(nn.Module):
    def __init__(self):
        super().__init__();self.hidden=nn.Linear(64,128,bias=False);self.head=nn.Linear(128,10)
    def forward(self,x):return self.head(self.hidden(x).relu())
def main(seed):
    torch.set_num_threads(1);d=load_digits();x=d.data.astype(np.float32)/16-.5;y=d.target;tr,te=train_test_split(np.arange(len(y)),test_size=.3,random_state=seed,stratify=y);rng=np.random.default_rng(seed);xt=torch.from_numpy(x[tr]);yt=torch.from_numpy(y[tr]);xq=x[te].astype(float);rows=[];checks=[]
    for name,cls in [('mlp',MLP),('cnn',CNN)]:
        torch.manual_seed(seed);m=cls();opt=torch.optim.Adam(m.parameters(),lr=.01);t=time.perf_counter()
        for i in range(120):
            opt.zero_grad();loss=nn.functional.cross_entropy(m(xt),yt);loss.backward();opt.step()
        prep=time.perf_counter()-t;m=m.double().eval()
        with torch.no_grad(): teacher=m(torch.from_numpy(xq)).numpy()
        if name=='cnn':w,v,b=compile_cnn(m.conv,m.head)
        else:w=m.hidden.weight.detach().numpy();v=m.head.weight.detach().numpy().T;b=m.head.bias.detach().numpy()
        q=np.maximum(xq@w.T,0);np.testing.assert_allclose(q@v+b,teacher,atol=1e-10,rtol=1e-10);full=balanced_accuracy_score(y[te],teacher.argmax(1));g=relu_gram(w);var=max(float(np.mean((teacher-teacher.mean(0))**2)),1e-12);den=max(float(np.trace(v.T@g@v)),1e-12)
        checks.append(dict(seed=seed,arch=name,teacher_acc=full,compile_max_error=float(np.max(abs(q@v+b-teacher))),original_params=sum(p.numel() for p in m.parameters()),dense_params=w.size+v.size+b.size,nonzero_params=int(np.count_nonzero(w)+np.count_nonzero(v)+np.count_nonzero(b)),train_s=prep))
        score=np.linalg.norm(w,axis=1)*np.linalg.norm(v,axis=1);noise=np.maximum(rng.uniform(-.5,.5,(256,64))@w.T,0);real=np.maximum(x[rng.choice(tr,256,replace=False)].astype(float)@w.T,0)
        for k in (16,32,64):
            for method in ('random_refit','magnitude_mask','magnitude_refit','gaussian','noise','real_calibration'):
                start=time.perf_counter()
                if method=='random_refit':s=rng.choice(len(w),k,replace=False);c=fit_subset(g,v,s)
                elif method.startswith('magnitude'):
                    s=np.argsort(score)[-k:];c=v[s] if method=='magnitude_mask' else fit_subset(g,v,s)
                else:
                    gram=g if method=='gaussian' else (noise.T@noise/len(noise) if method=='noise' else real.T@real/len(real));s=choose(gram,v,k);c=fit_subset(gram,v,s)
                ms=(time.perf_counter()-start)*1000;p=q[:,s]@c+b;gv=np.trace(v.T@g@v)-2*np.trace(c.T@g[s]@v)+np.trace(c.T@g[np.ix_(s,s)]@c)
                rows.append(dict(seed=seed,arch=name,k=k,method=method,acc=balanced_accuracy_score(y[te],p.argmax(1)),teacher_acc=full,logit_nmse=float(np.mean((p-teacher)**2)/var),gaussian_nmse=float(max(gv,0)/den),fit_ms=ms,stored_params=w[s].size+c.size+b.size))
                if seed==6101 and k==32 and method=='gaussian':np.savez_compressed(P/f'export_{name}.npz',w=w[s],v=c,b=b);np.savez_compressed(P/f'probe_{name}.npz',x=xq,p=p)
    with (P/f'rows_{seed}.csv').open('w',newline='') as f:wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    (P/f'checks_{seed}.json').write_text(json.dumps(checks,indent=2)+'\n');print(seed,checks,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
