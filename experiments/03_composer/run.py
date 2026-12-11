import itertools,json,time,platform
import numpy as np
import torch
from composer import Net,combine,fit_mixer
from pathlib import Path
PRIM=np.eye(4)
PAIRS=np.array([np.eye(4)[i]*a+np.eye(4)[j]*b for i,j in itertools.combinations(range(4),2) for a,b in [(1.,.7),(-.6,1.)]])
TEST=np.array([[1.,.7,-.5,0.],[.8,0.,1.,-.7],[0.,-.6,.5,1.],[-.5,1.,0.,.8],[.5,-.7,.8,1.]])
NAMES=['sin + .7 square - .5 cos','.8 sin + cos - .7 cube','-.6 square + .5 cos + cube','-.5 sin + square + .8 cube','.5 sin - .7 square + .8 cos + cube']
def truth(x): return np.stack([np.sin(np.pi*x),x*x,np.cos(np.pi*x),x**3],axis=-1)
def train_models(desc,seed,width=32,steps=1000):
    torch.manual_seed(seed)
    count=len(desc)
    x=torch.rand(count,256,1)*2-1
    v=torch.cat([torch.sin(torch.pi*x),x*x,torch.cos(torch.pi*x),x**3],dim=-1)
    y=(v*torch.tensor(desc,dtype=torch.float32)[:,None,:]).sum(-1)
    w=torch.nn.Parameter(torch.randn(count,1,width)*1.2)
    b=torch.nn.Parameter(torch.rand(count,1,width)*2-1)
    a=torch.nn.Parameter(torch.randn(count,1,width)*.15)
    c=torch.nn.Parameter(torch.zeros(count,1))
    opt=torch.optim.Adam([w,b,a,c],lr=.01)
    for i in range(steps):
        if i==700:
            for group in opt.param_groups: group['lr']=.003
        opt.zero_grad()
        pred=(torch.relu(x*w+b)*a).sum(-1)+c
        ((pred-y).square().mean(dim=1).sum()).backward();opt.step()
    return [Net(w[i,0].detach().numpy().astype(float),b[i,0].detach().numpy().astype(float),a[i,0].detach().numpy().astype(float),float(c[i,0].detach())) for i in range(count)]
def nmse(y,p): return float(np.mean((y-p)**2)/np.var(y))
def main():
    torch.set_num_threads(1); start=time.perf_counter();rows=[];saved={}
    for seed in range(5):
        rng=np.random.default_rng(1000+seed)
        nets=train_models(np.vstack([PRIM,PAIRS]),100+seed)
        primitives,pairs=nets[:4],nets[4:]
        shuffled=[Net(n.w.copy(),n.b.copy(),rng.permutation(n.a),n.c) for n in primitives]
        random=[Net(rng.normal(0,1.2,32),rng.uniform(-1,1,32),rng.normal(0,.15,32),0.) for _ in range(4)]
        pair_basis=[pairs[i] for i in [0,3,8,11]]
        dictionaries={'learned_primitive':primitives,'learned_shuffled':shuffled,'learned_random':random,'learned_pair_basis':pair_basis,'all_pair_linear':pairs}
        mixers={k:fit_mixer(v,pairs,PAIRS) for k,v in dictionaries.items()}
        refs=train_models(TEST,200+seed)
        x=np.linspace(-1,1,2001); t=truth(x)
        for j,d in enumerate(TEST):
            y=t@d
            nearest=pairs[np.argmin(np.linalg.norm(PAIRS-d,axis=1))]
            predictions={k:combine(v,d@mixers[k]) for k,v in dictionaries.items()}
            predictions.update(manual_primitive=combine(primitives,d),nearest_pair=nearest,conventional=refs[j])
            for k,n in predictions.items():
                rows.append({'seed':seed,'task':j,'method':k,'nmse':nmse(y,n(x)),'width':len(n.w)})
                if seed==0 and j==0:
                    saved[k+'_w']=n.w;saved[k+'_b']=n.b;saved[k+'_a']=n.a;saved[k+'_c']=np.array(n.c)
        print('seed',seed,'complete',flush=True)
    methods=sorted(set(r['method'] for r in rows)); summary={}
    for method in methods:
        means=np.array([np.mean([r['nmse'] for r in rows if r['seed']==s and r['method']==method]) for s in range(5)])
        summary[method]={'mean':float(means.mean()),'seed_sd':float(means.std(ddof=1)),'seed_means':means.tolist()}
    result={'protocol':'exploratory; fixed before first run; 5 seeds x 5 held-out combinations','tasks':NAMES,'descriptors':TEST.tolist(),'rows':rows,'summary':summary,'seconds':time.perf_counter()-start,'torch':torch.__version__,'device':'cpu','python':platform.python_version()}
    Path('results.json').write_text(json.dumps(result,indent=2));np.savez('example_generated_weights.npz',**saved)
    print(json.dumps({k:v['mean'] for k,v in summary.items()},indent=2));print('seconds',result['seconds'])
if __name__=='__main__':main()
