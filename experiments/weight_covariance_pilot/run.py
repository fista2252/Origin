import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import csv,time,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from circuit import compile_cnn,choose,fit_subset
from metric import gram,prior
P=Path(__file__).resolve().parent
class MLP(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.hidden=nn.Linear(d,128,bias=False);self.head=nn.Linear(128,c)
    def forward(self,x):return self.head(self.hidden(x).relu())
class CNN(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(1,6,3,padding=1,bias=False);self.head=nn.Linear(96,10)
    def forward(self,x):return self.head(nn.functional.avg_pool2d(self.conv(x.reshape(-1,1,8,8)).relu(),2).flatten(1))
def main(seed):
    torch.set_num_threads(1);rows=[]
    for dataset,arch in [('digits','mlp'),('digits','cnn'),('cancer','mlp')]:
        d=load_digits() if dataset=='digits' else load_breast_cancer();x=d.data.astype(np.float32);y=d.target;tr,te=train_test_split(np.arange(len(y)),test_size=.3,random_state=seed,stratify=y)
        if dataset=='digits':x=x/16-.5
        else:x=np.clip((x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-6),-8,8)
        rng=np.random.default_rng(seed);torch.manual_seed(seed);m=CNN() if arch=='cnn' else MLP(x.shape[1],len(np.unique(y)));xt=torch.from_numpy(x[tr]);yt=torch.from_numpy(y[tr]);opt=torch.optim.Adam(m.parameters(),lr=.01)
        for i in range(120):
            opt.zero_grad();loss=nn.functional.cross_entropy(m(xt),yt);loss.backward();opt.step()
        m=m.double().eval();xq=x[te].astype(float)
        with torch.no_grad():teacher=m(torch.from_numpy(xq)).numpy()
        if arch=='cnn':w,v,b=compile_cnn(m.conv,m.head)
        else:w=m.hidden.weight.detach().numpy();v=m.head.weight.detach().numpy().T;b=m.head.bias.detach().numpy()
        q=np.maximum(xq@w.T,0);np.testing.assert_allclose(q@v+b,teacher,atol=1e-10,rtol=1e-10)
        full=balanced_accuracy_score(y[te],teacher.argmax(1));var=max(float(np.mean((teacher-teacher.mean(0))**2)),1e-12)
        rand=rng.normal(size=w.shape);rand*=np.linalg.norm(w,axis=1,keepdims=True)/np.maximum(np.linalg.norm(rand,axis=1,keepdims=True),1e-15)
        noise=np.maximum(rng.normal(size=(256,w.shape[1]))@w.T,0);real=np.maximum(x[rng.choice(tr,256,replace=False)].astype(float)@w.T,0)
        metrics={'isotropic':gram(w,np.eye(w.shape[1])),'weight_diag':gram(w,prior(w,v,'diag')),'weight_full':gram(w,prior(w,v,'full')),'random_prior':gram(w,prior(rand,v,'full')),'noise':noise.T@noise/len(noise),'real':real.T@real/len(real)}
        for k in (16,32,64):
            for method,g in metrics.items():
                t=time.perf_counter();s=choose(g,v,k);c=fit_subset(g,v,s);ms=(time.perf_counter()-t)*1000;p=q[:,s]@c+b
                rows.append(dict(seed=seed,dataset=dataset,arch=arch,k=k,method=method,accuracy=balanced_accuracy_score(y[te],p.argmax(1)),teacher_accuracy=full,logit_nmse=float(np.mean((p-teacher)**2)/var),selection_fit_ms=ms,units=len(s),dense_params=w[s].size+c.size+b.size,original_params=sum(p.numel() for p in m.parameters())))
                if seed==6201 and k==32 and method=='weight_full':np.savez_compressed(P/f'export_{dataset}_{arch}.npz',w=w[s],v=c,b=b,x=xq,p=p)
    with (P/f'rows_{seed}.csv').open('w',newline='') as f:writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(seed,len(rows),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
