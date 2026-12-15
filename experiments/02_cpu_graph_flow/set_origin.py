"""Exploratory dictionary-conditioned equivariant flow; no task examples in training."""
import argparse,csv,json,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import origin as o

class Dictionary(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(17,32),nn.SiLU(),nn.Linear(32,12)); self.dec=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,17))
    def forward(self,x): return self.dec(self.enc(x))

def mlp(a,b,c): return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))
class GraphFlow(nn.Module):
    def __init__(self):
        super().__init__(); self.dictionary=Dictionary(); self.dictionary.requires_grad_(False)
        self.first=mlp(17+12+6,48,32); self.second=mlp(4+6,48,32)
        self.msg1=mlp(32*4,64,32); self.msg2=mlp(32*4,64,32)
        self.read1=mlp(32,48,17); self.read2=mlp(32,48,2); self.bias=mlp(65,32,1)
        self.q=nn.Linear(32,16); self.k=nn.Linear(32,16); self.edge_scale=nn.Linear(32,1); self.edge_shift=nn.Linear(32,1)
        self.edge_mix=nn.Linear(3,1)
    def forward(self,w,c,t):
        a,b,e,d,v,f=o.unpack(w); c=torch.cat((c,t),-1); u=torch.cat((a,b.unsqueeze(-1)),-1)
        # First layer features have fixed input coordinates. Second-layer row statistics
        # are invariant to first-layer ordering. Edges maintain actual relationships.
        h=self.first(torch.cat((u,self.dictionary.enc(u),c[:,None,:].expand(-1,u.size(1),-1)),-1))
        j=self.second(torch.cat((d[:,:,None],v.transpose(1,2),e.mean(-1,keepdim=True),e.square().mean(-1,keepdim=True),c[:,None,:].expand(-1,e.size(1),-1)),-1))
        h0,j0=h,j
        h=h+self.msg1(torch.cat((h,(e.transpose(1,2)@j)/e.size(1),h.mean(1,keepdim=True).expand_as(h),j.mean(1,keepdim=True).expand_as(h)),-1))
        j=j+self.msg2(torch.cat((j,(e@h0)/e.size(2),j.mean(1,keepdim=True).expand_as(j),h0.mean(1,keepdim=True).expand_as(j)),-1))
        au=self.read1(h); dv=self.read2(j)
        ee=self.edge_mix(torch.stack((e,(self.q(j)@self.k(h).transpose(1,2))/4,self.edge_scale(j)+self.edge_shift(h).transpose(1,2)),-1)).squeeze(-1)
        ff=self.bias(torch.cat((h.mean(1),j.mean(1),f),-1))
        return torch.cat((au[:,:,:16].flatten(1),au[:,:,16],ee.flatten(1),dv[:,:,0],dv[:,:,1],ff),-1)

def batch(arm,W,A,AF,AA,aux,g):
    dev=W.device; ix=torch.randint(len(W),(8,),generator=g,device=dev); jx=torch.randint(len(aux),(8,),generator=g,device=dev); kx=torch.randint(len(W),(8,),generator=g,device=dev)
    only=arm in ('A1','A2'); real=torch.cat((W[ix],W[kx] if only else aux[jx])); f=torch.cat((torch.zeros(8,dtype=torch.long,device=dev),torch.zeros(8,dtype=torch.long,device=dev) if only else AF[jx])); a=torch.cat((A[ix],A[kx] if only else AA[jx])); return real,f,a

def train(arm,seed,W,A,AF,AA,aux,steps,dict_steps,dict_arm=None,dict_aux=None):
    dev=W.device; torch.manual_seed(seed); net=GraphFlow().to(dev); g=o.gen(seed+4000,dev); start=time.perf_counter()
    net.dictionary.requires_grad_(True); opt=torch.optim.Adam(net.dictionary.parameters(),lr=.001)
    for _ in range(dict_steps):
        w,_,_=batch(dict_arm or arm,W,A,AF,AA,aux if dict_aux is None else dict_aux,g); a,b,*_=o.unpack(w); u=torch.cat((a,b[:,:,None]),-1); l=(net.dictionary(u)-u).square().mean((1,2)); loss=l[:8].mean() if (dict_arm or arm)=='A1' else l.mean(); opt.zero_grad();loss.backward();opt.step()
    net.dictionary.requires_grad_(False); opt=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=.001); g=o.gen(seed+1000,dev)
    for _ in range(steps):
        real,f,a=batch(arm,W,A,AF,AA,aux,g); z=torch.randn(real.shape,generator=g,device=dev); t=torch.rand(16,1,generator=g,device=dev); out=net(z*(1-t)+real*t,o.cond(f,a),t); losses=(out-(real-z)).square().mean(1); loss=losses[:8].mean() if arm=='A1' else losses.mean();opt.zero_grad();loss.backward();opt.step()
    if dev.type=='cuda': torch.cuda.synchronize()
    return net,time.perf_counter()-start

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu',choices=['cpu','cuda']);p.add_argument('--zoo',default='results');p.add_argument('--out',default='set_results');p.add_argument('--steps',type=int,default=600);p.add_argument('--dict-steps',type=int,default=150);p.add_argument('--seeds',type=int,nargs='+',default=[101,202]);p.add_argument('--threads',type=int,default=2);p.add_argument('--resume',action='store_true');args=p.parse_args();torch.set_num_threads(args.threads);dev=torch.device(args.device);out=Path(args.out);out.mkdir(exist_ok=True,parents=True); start=time.perf_counter(); data=np.load(Path(args.zoo)/'zoo.npz'); manifest=json.loads((Path(args.zoo)/'manifest.json').read_text()); n=len(manifest['source']); W=torch.from_numpy(data['weights']).to(dev); I=torch.from_numpy(data['initial']).to(dev); target=W[:n]; aux=W[n:]; mu,sd=o.normalize_stats(target); T=(target-mu)/sd; A=torch.tensor([r['a'] for r in manifest['source']],device=dev); AF=torch.tensor([r['family'] for r in manifest['auxiliary']],device=dev); AA=torch.tensor([r['a'] for r in manifest['auxiliary']],device=dev); shuf=torch.stack([o.shuffle(w,o.gen(9000+i,dev)) for i,w in enumerate(aux)]); rows=[]; timing={}; evaluations={a:o.evaluation(a,dev) for a in o.VAL+o.TEST}; ref=target[0]; aligned=torch.stack([o.align(w,ref) for w in target]); source_z=(aligned-mu)/sd; center=source_z.mean(0); basis=torch.linalg.svd(source_z-center,full_matrices=False).Vh[:len(source_z)-1]
    if args.resume and (out/'metrics.csv').exists():
        with (out/'metrics.csv').open() as f:
            rows=[{k:(int(v) if k in ('seed','sample') else float(v) if k not in ('arm','split') else v) for k,v in r.items()} for r in csv.DictReader(f)]
    for seed in args.seeds:
        for arm,aw in [('A1',aux),('A2',aux),('B',aux),('C',shuf),('R',I[n:])]:
            existing=[r for r in rows if r['arm']==arm and r['seed']==seed]
            if len(existing)==50 and (out/f'graph_{arm}_{seed}.pt').exists(): continue
            rows=[r for r in rows if not (r['arm']==arm and r['seed']==seed)]
            net,secs=train(arm,seed,T,A,AF,AA,(aw-mu)/sd,args.steps,args.dict_steps); timing[f'{arm}_{seed}']=secs
            for a in o.VAL+o.TEST:
                w=o.generate(net,a,seed+20000+int(a*1000),dev)*sd+mu; x,y=evaluations[a]; scores=o.nmse(w,x,y); zw=(torch.stack([o.align(v,ref) for v in w])-mu)/sd; delta=zw-center; nd=torch.cdist(zw,source_z).min(1).values/math.sqrt(o.P); residual=(delta-(delta@basis.T)@basis).norm(dim=1)/math.sqrt(o.P); fun=(o.predict(w,x[:256])[:,None,:]-o.predict(target,x[:256])[None,:,:]).square().mean(-1).min(1).values/y.var(unbiased=False)
                for i in range(len(w)): rows.append(dict(arm=arm,seed=seed,a=a,split='test' if a in o.TEST else 'val',sample=i,nmse=float(scores[i]),nearest_aligned_rms=float(nd[i]),source_span_residual=float(residual[i]),nearest_function_nmse=float(fun[i])))
            with (out/'metrics.csv').open('w',newline='') as f: wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
            torch.save(net.state_dict(),out/f'graph_{arm}_{seed}.pt'); print(arm,seed,round(secs,2),np.mean([r['nmse'] for r in rows if r['arm']==arm and r['seed']==seed and r['split']=='test']),flush=True)
    summary={arm:{'mean':float(np.mean([r['nmse'] for r in rows if r['arm']==arm and r['split']=='test'])),'per_seed':{str(s):float(np.mean([r['nmse'] for r in rows if r['arm']==arm and r['seed']==s and r['split']=='test'])) for s in args.seeds}} for arm in ('A1','A2','B','C','R')}; (out/'summary.json').write_text(json.dumps(dict(args=vars(args),parameters=sum(p.numel() for p in GraphFlow().parameters()),timing=timing,invocation_seconds=time.perf_counter()-start,summary=summary),indent=2));print(summary,flush=True)
if __name__=='__main__':main()
