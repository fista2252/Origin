import json,time
import numpy as np
import torch
from lab import Spline,extract,forward,compose,product_approx,compile_net,combine,active_identify
from pathlib import Path

def rms(a):return float(np.sqrt(np.mean(np.asarray(a)**2)))
def nmse(p,y):return float(np.mean((p-y)**2)/max(np.var(y),1e-12))
def params(l):return sum(w.size+b.size for w,b in l)
def train(seed,kind):
    torch.manual_seed(seed);net=torch.nn.Sequential(torch.nn.Linear(1,12),torch.nn.ReLU(),torch.nn.Linear(12,12),torch.nn.ReLU(),torch.nn.Linear(12,1)).double()
    opt=torch.optim.Adam(net.parameters(),lr=.01);x=torch.linspace(-1,1,257,dtype=torch.float64)[:,None]
    y=torch.sin(torch.pi*x)*.8 if kind==0 else .7*x*x-.35
    for _ in range(650):
        opt.zero_grad();loss=((net(x)-y)**2).mean();loss.backward();opt.step()
    return [(m.weight.detach().numpy().copy(),m.bias.detach().numpy().copy()) for m in net if isinstance(m,torch.nn.Linear)]
def sym(l,rng):
    l=[(w.copy(),b.copy()) for w,b in l]
    for i in range(len(l)-1):
        w,b=l[i];p=rng.permutation(len(b));s=np.exp(rng.uniform(-3,3,len(b)));l[i]=(w[p]*s[:,None],b[p]*s);wn,bn=l[i+1];l[i+1]=(wn[:,p]/s[None,:],bn)
    return l

def run():
    t=time.perf_counter();torch.set_num_threads(1);rng=np.random.default_rng(782);x=np.linspace(-1,1,10001);rows=[]
    for seed in range(10):
        a,b=train(100+seed,0),train(300+seed,1);f,g=extract(a),extract(b)
        a2=sym(a,rng);f2=extract(a2)
        # Compose within a known bounded domain, rescale only if source overshoots.
        k=max(1.,float(np.max(abs(f.y))));fn=Spline(f.x,f.y/k)
        summed=combine([f,g],[1,1]);comp=compose(g,fn);prod=product_approx(f,g,24)
        refprod=f(x)*g(x);u=np.linspace(-1,1,len(prod.x));uniform=Spline(u,f(u)*g(u))
        flat=lambda l:np.concatenate([np.r_[w.ravel(),b] for w,b in l])
        rows.append(dict(seed=seed,source_params=params(a),raw_relative_distance=float(np.linalg.norm(flat(a)-flat(a2))/np.linalg.norm(flat(a))),symmetry_output_max=float(np.max(abs(forward(a,x)-forward(a2,x)))),canonical_max=float(np.max(abs(f(x)-f2(x)))),same_knot_count=bool(len(f.x)==len(f2.x)),canonical_knot_max=float(np.max(abs(f.x-f2.x))) if len(f.x)==len(f2.x) else None,extract_max=float(np.max(abs(f(x)-forward(a,x)))),source_f_nmse=nmse(f(x),.8*np.sin(np.pi*x)),source_g_nmse=nmse(g(x),.7*x*x-.35),sum_compile_max=float(np.max(abs(forward(compile_net(summed),x)-(forward(a,x)+forward(b,x))))),composition_compile_max=float(np.max(abs(forward(compile_net(comp),x)-forward(b,forward(a,x)/k)))),product_adaptive_nmse=nmse(forward(compile_net(prod),x),refprod),product_uniform_nmse=nmse(forward(compile_net(uniform),x),refprod),product_adaptive_max=float(np.max(abs(prod(x)-refprod))),product_uniform_max=float(np.max(abs(uniform(x)-refprod))),sum_params=params(compile_net(summed)),compose_params=params(compile_net(comp)),product_params=params(compile_net(prod)),uniform_params=params(compile_net(uniform)),composition_true_nmse=nmse(comp(x),.7*(.8*np.sin(np.pi*x)/k)**2-.35),product_true_nmse=nmse(prod(x),.8*np.sin(np.pi*x)*(.7*x*x-.35))))
    # Intervention representation stress test: random shallow networks with explicit distinct breakpoints.
    # Duplicate the strongest unit into 10 identical contributions, preserving the function.
    causal=[]
    for seed in range(100):
        w=rng.uniform(.5,2,8);knots=np.sort(rng.uniform(-.85,.85,8));v=rng.normal(size=8);c=rng.normal();h=np.maximum(x[:,None]*w-w*knots,0)*v
        rms0=np.sqrt(np.mean(h*h,axis=0));j=int(np.argmax(rms0));ids=np.r_[np.delete(np.arange(8),j),np.repeat(j,10)];mult=np.r_[np.ones(7),np.full(10,.1)];h2=h[:,ids]*mult
        rms2=np.sqrt(np.mean(h2*h2,axis=0));new=ids[np.argmax(rms2)];group=np.column_stack([h2[:,ids==i].sum(1) for i in range(8)]);rms_group=np.sqrt(np.mean(group**2,axis=0))
        causal.append(dict(seed=seed,function_max=float(np.max(abs(h.sum(1)+c-(h2.sum(1)+c)))),raw_top_preserved=bool(j==new),group_top_preserved=bool(j==np.argmax(rms_group)),raw_largest_relative=float(max(rms2)/max(rms0)),group_fingerprint_max=float(np.max(abs(rms_group-rms0)))))
    # Each library function is a narrow triangular bump, exactly a 3-ReLU network.
    # Query target at selected points only; library predictions known. All targets are in library in primary test.
    active=[];qgrid=np.linspace(-1,1,257)
    budgets=[2,4,8,16,32]
    for seed in range(20):
        centers=np.linspace(-.94,.94,48)+rng.uniform(-.008,.008,48);widths=rng.uniform(.018,.09,48)
        pred=np.maximum(1-abs(qgrid[None,:]-centers[:,None])/widths[:,None],0)
        # fixed nonadaptive prior variance, evenly spaced grid, random; choose no repeats.
        fixed=np.argsort(-np.var(pred,axis=0));
        for target in range(len(pred)):
            order=rng.permutation(len(qgrid));
            for budget in budgets:
                grid=np.round(np.linspace(0,len(qgrid)-1,budget+2)[1:-1]).astype(int)
                for name,ordr in [('adaptive',None),('fixed_variance',fixed),('grid',grid),('random',order)]:
                    guess,qs=active_identify(pred,pred[target],budget,ordr)
                    active.append(dict(zoo=seed,target=target,budget=budget,method=name,correct=bool(guess==target),queries=len(qs)))
    # Show open-world limitation with shifted and rescaled tents outside the exact candidate library.
    # Unknown library members: no exact matches; measure confident wrong vs unresolved at budget 8.
    ood=[]
    for seed in range(20):
        centers=np.linspace(-.92,.92,48);widths=rng.uniform(.018,.09,48);pred=np.maximum(1-abs(qgrid[None,:]-centers[:,None])/widths[:,None],0)
        for j in range(48):
            c=centers[j]+rng.uniform(.006,.017);w=widths[j]*rng.uniform(.7,1.3);target=np.maximum(1-abs(qgrid-c)/w,0)
            guess,qs=active_identify(pred,target,8);ood.append(dict(identified_any=bool(guess>=0),queries=len(qs)))
    means={key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in ('seed','canonical_knot_max')};means['canonical_knot_max']=max(r['canonical_knot_max'] or 0 for r in rows)
    ac={str(b):{m:float(np.mean([r['correct'] for r in active if r['budget']==b and r['method']==m])) for m in ['adaptive','fixed_variance','grid','random']} for b in budgets}
    ca={key:float(np.mean([r[key] for r in causal])) for key in causal[0] if key!='seed'}
    result=dict(composition=rows,composition_means=means,interventions=causal,intervention_means=ca,active=active,active_accuracy=ac,ood_false_identifications=float(np.mean([r['identified_any'] for r in ood])),ood_trials=len(ood),runtime_seconds=time.perf_counter()-t)
    Path('results.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['composition_means','intervention_means','active_accuracy','ood_false_identifications','ood_trials','runtime_seconds']},indent=2))
if __name__=='__main__':run()
