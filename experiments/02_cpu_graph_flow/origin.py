import argparse, csv, hashlib, json, math, os, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment

TRAIN=(0.,.2,.4,.6,.8,1.); VAL=(.1,.7); TEST=(.3,.5,.9)
SHAPES=((32,16),(32,),(32,32),(32,),(1,32),(1,)); P=1633
class Target(nn.Sequential):
    def __init__(self): super().__init__(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))
def pack(m): return torch.cat([p.detach().flatten() for p in m.parameters()])
def unpack(w):
    if w.shape[-1]!=P: raise ValueError('invalid weight length')
    return [v.reshape(*w.shape[:-1],*s) for v,s in zip(w.split([math.prod(s) for s in SHAPES],dim=-1),SHAPES)]
def load(m,w):
    with torch.no_grad():
        for p,v in zip(m.parameters(),unpack(w)): p.copy_(v)
    return m
def predict(w,x):
    a,b,c,d,e,f=unpack(w)
    if x.ndim==2: x=x.expand(w.shape[0],-1,-1)
    h=(x@a.transpose(-1,-2)+b[:,None,:]).relu()
    h=(h@c.transpose(-1,-2)+d[:,None,:]).relu()
    return (h@e.transpose(-1,-2)+f[:,None,:]).squeeze(-1)
def permute(w,p,q):
    a,b,c,d,e,f=unpack(w)
    return torch.cat([v.reshape(-1) for v in (a[p],b[p],c[q][:,p],d[q],e[:,q],f)])
def align(w,ref):
    a,b,c,d,e,f=unpack(w); ar,br,cr,dr,er,fr=unpack(ref)
    def match(x,y):
        sim=nn.functional.normalize(y,dim=1)@nn.functional.normalize(x,dim=1).T
        _,idx=linear_sum_assignment(-sim.detach().cpu().numpy()); return torch.as_tensor(idx,device=w.device)
    p=match(torch.cat((a,b[:,None]),1),torch.cat((ar,br[:,None]),1))
    q=match(torch.cat((c[:,p],d[:,None]),1),torch.cat((cr,dr[:,None]),1))
    return permute(w,p,q)
def shuffle(w,g): return torch.cat([v.flatten()[torch.randperm(v.numel(),generator=g,device=w.device)] for v in unpack(w)])
@torch.no_grad()
def nmse(w,x,y): return ((predict(w,x)-y).square().mean(-1)/y.var(unbiased=False).clamp_min(1e-8))
def cond(f,a): return torch.cat([nn.functional.one_hot(f.long(),4).float(),a[:,None]],1)
class Flow(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(P+6,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,P))
    def forward(self,w,c,t): return self.net(torch.cat((w,c,t),1))
def task(x,f,a):
    # Input formula only used by the zoo builder and evaluator, never generator optimizer.
    v1=torch.sin(2*x[...,0]+x[...,1])+.3*x[...,2]*x[...,3]
    v2=torch.cos(x[...,4]-2*x[...,5])+.3*x[...,6]*x[...,7]
    grid=x.reshape(*x.shape[:-1],4,4)
    v3=torch.sin(2*(grid[...,0,:].mean(-1)-grid[...,3,:].mean(-1)))+.3*(grid[...,1,:]*grid[...,2,:]).mean(-1)
    v4=torch.sin(3*(x[...,1:]-x[...,:-1]).abs().mean(-1))+.3*x[...,0]
    v5=torch.sin(2*x[...,8]+x[...,9])+.3*torch.cos(3*x[...,10])
    return torch.where(f==0,a*v1+(1-a)*v2,torch.where(f==1,v3,torch.where(f==2,v4,v5)))
def gen(seed,device): return torch.Generator(device=device).manual_seed(seed)
def rand_init(seed,device):
    torch.manual_seed(seed); return pack(Target()).to(device)
def build(records,device,epochs=60):
    w=torch.stack([rand_init(r['seed'],device) for r in records]); initial=w.clone(); w.requires_grad_()
    xs=torch.stack([torch.rand(1024,16,generator=gen(r['seed']+100000,device),device=device)*2-1 for r in records]); f=torch.tensor([r['family'] for r in records],device=device)[:,None]; a=torch.tensor([r['a'] for r in records],device=device)[:,None]; ys=task(xs,f,a)
    opt=torch.optim.Adam([w],lr=.004)
    # independently trained models; disjoint parameters and examples, sum losses to avoid coupling
    g=gen(900001,device)
    for ep in range(epochs):
        for ix in torch.randperm(1024,generator=g,device=device).split(128):
            loss=(predict(w,xs[:,ix])-ys[:,ix]).square().mean(1).sum(); opt.zero_grad(); loss.backward(); opt.step()
    return w.detach(),initial

def make_records(conditions,n,start,f=0):
    return [dict(family=f,a=a,seed=start+i*n+j,lineage=f'{start+i*n+j}') for i,a in enumerate(conditions) for j in range(n)]
def evaluation(a,device):
    x=torch.rand(2048,16,generator=gen(700000+int(round(a*1000)),device),device=device)*2-1
    return x,task(x,torch.tensor(0,device=device),torch.tensor(a,device=device))
def normalize_stats(w):
    means=[]; scales=[]
    for v in unpack(w):
        means.extend([float(v.mean())]*v[0].numel()); scales.extend([max(float(v.std()),1e-4)]*v[0].numel())
    return torch.tensor(means,device=w.device),torch.tensor(scales,device=w.device)
def train_flow(arm,seed,W,A,AF,AA,aux,steps):
    device=W.device; torch.manual_seed(seed); net=Flow().to(device); opt=torch.optim.Adam(net.parameters(),lr=.001); g=gen(seed+1000,device)
    start=time.perf_counter()
    for step in range(steps):
        ix=torch.randint(len(W),(8,),generator=g,device=device); jx=torch.randint(len(aux),(8,),generator=g,device=device); kx=torch.randint(len(W),(8,),generator=g,device=device)
        real=torch.cat([W[ix],W[kx] if arm in ('A1','A2') else aux[jx]]); f=torch.cat([torch.zeros(8,device=device,dtype=torch.long),torch.zeros(8,device=device,dtype=torch.long) if arm in ('A1','A2') else AF[jx]]); a=torch.cat([A[ix],A[kx] if arm in ('A1','A2') else AA[jx]])
        z=torch.randn(real.shape,generator=g,device=device); t=torch.rand(16,1,generator=g,device=device); out=net(z*(1-t)+real*t,cond(f,a),t); losses=(out-(real-z)).square().mean(1)
        loss=losses[:8].mean() if arm=='A1' else losses.mean(); opt.zero_grad(); loss.backward(); opt.step()
    if device.type=='cuda': torch.cuda.synchronize()
    return net,time.perf_counter()-start
@torch.no_grad()
def generate(net,a,seed,device,n=10):
    x=torch.randn(n,P,generator=gen(seed,device),device=device); c=cond(torch.zeros(n,device=device,dtype=torch.long),torch.full((n,),a,device=device))
    for step in range(24): x=x+net(x,c,torch.full((n,1),step/24,device=device))/24
    return x

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--device',choices=['cpu','cuda'],default='cpu'); parser.add_argument('--out',default='results'); parser.add_argument('--steps',type=int,default=600); parser.add_argument('--epochs',type=int,default=60); parser.add_argument('--seeds',type=int,nargs='+',default=[101,202]); parser.add_argument('--threads',type=int,default=2); args=parser.parse_args(); torch.set_num_threads(args.threads); device=torch.device(args.device); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); t0=time.perf_counter(); timing={}; rows=[]; novelty=[]
    def log(s): print(s,flush=True)
    src=make_records(TRAIN,8,1000); aux=make_records([.5],6,2000,1)+make_records([.5],5,3000,2)+make_records([.5],5,4000,3); refs=make_records(VAL+TEST,4,5000)
    assert len({r['lineage'] for r in src+aux+refs})==len(src+aux+refs)
    start=time.perf_counter(); W,I=build(src+aux,device,args.epochs); refW,_=build(refs,device,args.epochs); timing['zoo_and_refs_s']=time.perf_counter()-start; log(f'zoo built {timing["zoo_and_refs_s"]:.2f}s')
    np.savez_compressed(out/'zoo.npz',weights=W.cpu().numpy(),initial=I.cpu().numpy(),reference=refW.cpu().numpy()); (out/'manifest.json').write_text(json.dumps({'source':src,'auxiliary':aux,'reference':refs},indent=2));
    evaluations={a:evaluation(a,device) for a in VAL+TEST}; target=W[:len(src)]; ref=target[0].clone(); target=torch.stack([align(w,ref) for w in target]); auxW=torch.stack([align(w,ref) for w in W[len(src):]]); randomW=torch.stack([align(w,ref) for w in I[len(src):]]); shuf=torch.stack([shuffle(w,gen(9000+i,device)) for i,w in enumerate(auxW)]); mu,sd=normalize_stats(target); T=(target-mu)/sd; A=torch.tensor([r['a'] for r in src],device=device); AF=torch.tensor([r['family'] for r in aux],device=device); AA=torch.tensor([r['a'] for r in aux],device=device)
    def record(method,a,w,seed=0,diagnose=False):
        x,y=evaluations[a]; v=nmse(w,x,y); raw=(predict(w,x)-y).square().mean(-1)
        for i,(m,r) in enumerate(zip(v.tolist(),raw.tolist())): rows.append(dict(method=method,split='val' if a in VAL else 'test',a=a,seed=seed,sample=i,nmse=m,mse=r,finite=math.isfinite(m)))
        if diagnose:
            aligned=torch.stack([align(z,ref) for z in w]); z=(aligned-mu)/sd; nearest=torch.cdist(z,T).min(1).values/math.sqrt(P); centered=T-T.mean(0); basis=torch.linalg.svd(centered,full_matrices=False).Vh[:min(len(T)-1,P)]; delta=z-T.mean(0); residual=(delta-(delta@basis.T)@basis).norm(dim=1)/math.sqrt(P); fun=(predict(w,x[:256])[:,None,:]-predict(target,x[:256])[None,:,:]).square().mean(-1).min(1).values/y.var(unbiased=False); 
            for i in range(len(w)): novelty.append(dict(method=method,a=a,seed=seed,sample=i,nearest_aligned_rms=float(nearest[i]),source_affine_span_residual_rms=float(residual[i]),nearest_function_nmse=float(fun[i])))
    for a in VAL+TEST:
        ww=refW[[i for i,r in enumerate(refs) if r['a']==a]]; record('conventional',a,ww,diagnose=True)
    quality=np.mean([r['nmse'] for r in rows if r['split']=='test']); log(f'conventional test NMSE={quality:.4f} (quality gate <= .25)')
    # Baseline tuning only on validation. Paired sample seeds independent of test outcomes.
    means=torch.stack([T[A==a].mean(0) for a in TRAIN]); residuals=torch.cat([T[A==a]-means[i] for i,a in enumerate(TRAIN)]); _,sv,vh=torch.linalg.svd(residuals,full_matrices=False); k=12; basis=vh[:k]*sv[:k,None]/math.sqrt(len(T)-1)
    def interp(a):
        lo=min(int(a*5),4); alpha=(a-TRAIN[lo])/.2; return means[lo]*(1-alpha)+means[lo+1]*alpha
    def baseline(name,a,scale=0,seed=13):
        g=gen(seed+int(a*1000),device); n=10; nearest=torch.argmin((A-a).abs()).item(); base=T[nearest]
        if name=='random': return torch.stack([rand_init(seed*10000+int(a*1000)+i,device) for i in range(n)])
        if name=='nearest': return (base*sd+mu)[None].expand(n,-1)
        if name=='interpolation': return (interp(a)*sd+mu)[None].expand(n,-1)
        if name=='noise': z=base+scale*torch.randn(n,P,generator=g,device=device)
        elif name=='pca': z=interp(a)+scale*(torch.randn(n,k,generator=g,device=device)@basis)
        else:
            deg,lam=scale; X=torch.stack([A**i for i in range(deg+1)],1); Q=torch.tensor([a**i for i in range(deg+1)],device=device); coeff=torch.linalg.solve(X.T@X+lam*torch.eye(deg+1,device=device),X.T@T); z=(Q@coeff)[None].expand(n,-1)
        return z*sd+mu
    configs={'random':[0],'nearest':[0],'interpolation':[0],'noise':[0,.025,.05,.1,.2],'pca':[0,.1,.25,.5,1.],'ridge':[(d,l) for d in (1,2,3) for l in (.001,.01,.1)]}; chosen={}; val_scores={}
    for name,options in configs.items():
        scores=[float(torch.cat([nmse(baseline(name,a,o),*evaluations[a]) for a in VAL]).mean()) for o in options]; chosen[name]=options[int(np.argmin(scores))]; val_scores[name]=scores
        for a in VAL+TEST: record(name,a,baseline(name,a,chosen[name]),diagnose=a in TEST)
    best=min(configs,key=lambda n:min(val_scores[n])); log(f'validation-selected best baseline={best}')
    for seed in args.seeds:
        for arm,aw in [('A1',auxW),('A2',auxW),('B',auxW),('C',shuf),('R',randomW)]:
            net,secs=train_flow(arm,seed,T,A,AF,AA,(aw-mu)/sd,args.steps); timing[f'{arm}_{seed}_s']=secs; start=time.perf_counter()
            for a in VAL+TEST:
                generated=generate(net,a,seed+20000+int(a*1000),device)*sd+mu; record(arm,a,generated,seed,diagnose=a in TEST)
                for w in generated:
                    m=load(Target().to(device),w); assert all(torch.isfinite(p).all() for p in m.parameters())
            timing[f'{arm}_{seed}_eval_s']=time.perf_counter()-start; torch.save(net.state_dict(),out/f'flow_{arm}_{seed}.pt'); log(f'{arm} seed={seed}: train {secs:.2f}s test NMSE={np.mean([r["nmse"] for r in rows if r["method"]==arm and r["seed"]==seed and r["split"]=="test"]):.4f}')
    for name,data in [('metrics.csv',rows),('novelty.csv',novelty)]:
        with (out/name).open('w',newline='') as f: writer=csv.DictWriter(f,fieldnames=data[0].keys()); writer.writeheader(); writer.writerows(data)
    summary={}
    for method in sorted(set(r['method'] for r in rows)):
        rr=[r for r in rows if r['method']==method and r['split']=='test']; summary[method]={'mean':float(np.mean([r['nmse'] for r in rr])),'median':float(np.median([r['nmse'] for r in rr])),'sd':float(np.std([r['nmse'] for r in rr])),'n':len(rr),'per_condition':{str(a):float(np.mean([r['nmse'] for r in rr if r['a']==a])) for a in TEST},'per_seed':{str(s):float(np.mean([r['nmse'] for r in rr if r['seed']==s])) for s in sorted({r['seed'] for r in rr})},'finite':sum(r['finite'] for r in rr)}
    timing['total_s']=time.perf_counter()-t0
    meta=dict(args=vars(args),torch=torch.__version__,python=platform.python_version(),platform=platform.platform(),cuda_available=torch.cuda.is_available(),device=str(device),flow_parameters=sum(p.numel() for p in Flow().parameters()),timing=timing,baseline_configs=chosen,baseline_val_scores=val_scores,selected_baseline=best,source_quality_gate=bool(quality<=.25),source_count=len(src),aux_count=len(aux),reference_count=len(refs),summary=summary,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if device.type=='cuda': meta.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),gpu=torch.cuda.get_device_name())
    (out/'summary.json').write_text(json.dumps(meta,indent=2)); log(json.dumps(summary,indent=2))
if __name__=='__main__': main()
