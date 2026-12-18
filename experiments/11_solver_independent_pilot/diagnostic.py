"""Privileged true-group diagnostic; exploratory, not a deployable comparator."""
from run import Bank,response,tasks,torch,np
from solver import nonlinear,predict,ranks
import csv
from pathlib import Path
torch.set_num_threads(1);rows=[]
for seed in (31003,32003,33003):
 s=torch.load(f'bank_{seed}.pt',weights_only=False);b=Bank(24);b.load_state_dict(s['bank']);b.eval()
 for family,g,gi,t,x,y,z in tasks(seed,s['mu'],s['sd']):
  if family not in ('link','asymmetric'):continue
  a=response(b,x)[:,:12]
  for n in (32,64):
   for typ,zz in [('trained',a),('exact',z)]:
    for k in ('tanh','bent'):
     fit=nonlinear(zz[:n],y[:n],k,[g]);p=predict(zz[64:],fit);rows.append(dict(bank=seed,family=family,group='-'.join(map(str,g)),task=t,support=n,method=f'{typ}_truegroup_{k}',nmse=float(np.mean((p-y[64:])**2)/y[64:].var())))
with open('diagnostic.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Diagnostic rows',len(rows))
