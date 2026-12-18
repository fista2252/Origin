import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import time,json,csv,itertools,hashlib,sys
from pathlib import Path
import numpy as np
import torch
from run import Bank, response, truths, uniform, tasks, Export
from solver import adaptive, select_poly,predict
from fast import adaptive_fast
ROOT=Path(__file__).resolve().parent

def new_tasks(seed,mu,sd):
 used={g for _,g,*_ in tasks(seed,mu,sd)}
 for family,fs,arity in [('pair',7701,2),('triple',7702,3),('link',7703,3),('asymmetric',7704,3)]:
  groups=[g for g in itertools.combinations(range(12),arity) if g not in used];np.random.default_rng([seed,fs]).shuffle(groups);groups=groups[:2];used.update(groups)
  for gi,g in enumerate(groups):
   for t in (7711,7713):
    r=np.random.default_rng([seed,fs,t,*g]);x=uniform(r,1088);z=(truths(x,seed)-mu[:12])/sd[:12];a=z[:,g];signed=lambda n,lo,hi:r.uniform(lo,hi,n)*r.choice([-1,1],n);v=a@signed(arity,.30,.80)
    if family=='pair':y=v+signed(1,.70,1.35)[0]*a.prod(1)
    elif family=='triple':y=v+np.stack([a[:,i]*a[:,j] for i,j in itertools.combinations(range(3),2)],1)@signed(3,.20,.60)+signed(1,.50,.90)[0]*a.prod(1)
    elif family=='link':y=np.tanh(r.uniform(1.,2.5)*v+r.uniform(-.5,.5))+.15*v
    else:y=.70*v+.80*(np.sqrt(v*v+.15)-np.sqrt(.15))+.10*np.sin(2.15*v)
    yield family,g,gi,t,x,y+r.uniform(-.35,.35)

def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);rows=[];exports=[];start=time.perf_counter();(ROOT/'exports').mkdir(exist_ok=True)
 for seed in (int(sys.argv[1]),):
  path=ROOT.parent/'origin_solver_pilot'/f'bank_{seed}.pt';saved=torch.load(path,weights_only=False,map_location='cpu');print('bank keys',saved.keys(),flush=True)
  bank=Bank(24);rand=Bank(24);bank.load_state_dict(saved['bank']);rand.load_state_dict(saved['rand']);bank.eval();rand.eval();mu,sd=np.asarray(saved['mu']),np.asarray(saved['sd'])
  for i,(family,g,gi,t,x,y) in enumerate(new_tasks(seed,mu,sd)):
   if not int(sys.argv[2]) <= i < int(sys.argv[3]):continue
   tr=response(bank,x);zr=response(rand,x)[:,:12];zt=tr[:,:12];zu=tr[:,12:];yq=y[64:]
   for n,noise in [(32,0),(64,0),(64,.05)]:
    ys=y[:n].copy();ys+=np.random.default_rng([seed,t,*g,999]).normal(0,noise*ys.std(),n)
    methods=[('old',zt,adaptive),('grid',zt,adaptive_fast),('refine',zt,lambda a,b:adaptive_fast(a,b,True)),('poly',zt,select_poly),('random',zr,lambda a,b:adaptive_fast(a,b,True)),('unrelated',zu,lambda a,b:adaptive_fast(a,b,True))] if not noise else [('old',zt,adaptive),('refine',zt,lambda a,b:adaptive_fast(a,b,True))]
    # Counterbalance method order for timing.
    shift=(i+n+seed)%len(methods);methods=methods[shift:]+methods[:shift]
    for name,zz,fn in methods:
     begin=time.perf_counter();s=fn(zz[:n],ys);ms=(time.perf_counter()-begin)*1000;p=predict(zz[64:],s)
     rows.append(dict(bank=seed,family=family,group='-'.join(map(str,g)),task=t,support=n,noise=noise,method=name,nmse=float(np.mean((p-yq)**2)/yq.var()),fit_ms=ms,kind=s['kind'],selected='-'.join(map(str,s['ids']))))
     if name=='refine' and family=='link' and gi==0 and t==7711 and n==64 and not noise:
      m=torch.jit.trace(Export(bank,s).eval(),torch.zeros(17,8));dest=ROOT/'exports'/f'{seed}.pt';torch.jit.save(m,str(dest));np.savez_compressed(dest.with_suffix('.npz'),x=x[64:],y=yq,pred=p);exports.append(dict(bank=seed,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),params=sum(p.numel() for p in m.parameters()),kind=s['kind']))
   if (i+1)%4==0:print('scored',seed,i+1,round(time.perf_counter()-start,1),flush=True)
  with open(ROOT/f'results_{seed}_{sys.argv[2]}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
  (ROOT/f'exports_{seed}_{sys.argv[2]}.json').write_text(json.dumps(exports,indent=2))
 print('complete',len(rows),time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
