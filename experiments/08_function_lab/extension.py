"""Exploratory stress tests, run after primary experiment."""
import numpy as np,json,time
from pathlib import Path
from lab import Spline,compose,compile_net,active_identify

def partition_identify(pred,target,budget,eq):
    live=np.arange(len(pred));used=[]
    for j in range(budget):
        if len(live)==1:break
        # Minimize expected remaining candidate count under uniform posterior.
        scores=eq[live[:,None],live[None,:],:].sum(axis=(0,1)).astype(float)
        scores[used]=np.inf;q=int(scores.argmin());used.append(q)
        live=live[np.isclose(pred[live,q],target[q],rtol=1e-8,atol=1e-8)]
        if not len(live):return -1,used
    return (int(live[0]) if len(live)==1 else -1),used

def run():
    start=time.perf_counter();g=Spline([0,.5,1],[0,1,0]);f=Spline([0,1],[0,1]);growth=[]
    # Tent map T(x)=2relu(x)-4relu(x-.5) on [0,1]; repeat via width-2 layers.
    for d in range(1,15):
        f=compose(g,f);l=compile_net(f)
        growth.append(dict(depth=d,segments=len(f.x)-1,explicit_params=sum(w.size+b.size for w,b in l),original_deep_params=4+6*(d-1)+3))
    rng=np.random.default_rng(911);grid=np.linspace(-1,1,257);rows=[];ood={'reject':0,'ambiguous':0,'false_unique':0}
    for seed in range(20):
        centers=np.linspace(-.94,.94,48)+rng.uniform(-.008,.008,48);widths=rng.uniform(.018,.09,48);pred=np.maximum(1-abs(grid[None,:]-centers[:,None])/widths[:,None],0)
        eq=np.isclose(pred[:,None,:],pred[None,:,:],rtol=1e-8,atol=1e-8)
        for j in range(48):
            for method in ['partition','variance','grid']:
                if method=='partition':guess,qs=partition_identify(pred,pred[j],16,eq)
                else:guess,qs=active_identify(pred,pred[j],16,None if method=='variance' else np.round(np.linspace(0,256,18)[1:-1]).astype(int))
                rows.append(dict(zoo=seed,method=method,correct=bool(guess==j),queries=len(qs)))
            c=centers[j]+rng.uniform(.006,.017);w=widths[j]*rng.uniform(.7,1.3);t=np.maximum(1-abs(grid-c)/w,0)
            guess,qs=partition_identify(pred,t,16,eq);live=np.flatnonzero(np.all(np.isclose(pred[:,qs],t[qs][None,:],rtol=1e-8,atol=1e-8),axis=1));ood['false_unique' if guess>=0 else 'reject' if not len(live) else 'ambiguous']+=1
    results=dict(growth=growth,active_accuracy={m:float(np.mean([r['correct'] for r in rows if r['method']==m])) for m in ['partition','variance','grid']},active_rows=rows,ood=ood,runtime_seconds=time.perf_counter()-start)
    Path('extension_results.json').write_text(json.dumps(results,indent=2));print(json.dumps({k:v for k,v in results.items() if k!='active_rows'},indent=2))
if __name__=='__main__':run()
