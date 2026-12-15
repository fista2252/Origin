"""Post-pilot exploratory ablation. Only dictionary training population changes."""
import argparse,json,csv,time
from pathlib import Path
import numpy as np
import torch
import origin as o
import set_origin as s

def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='cpu',choices=['cpu','cuda']);p.add_argument('--seed',type=int,required=True);p.add_argument('--zoo',default='results');p.add_argument('--out',default='dictionary_results');p.add_argument('--threads',type=int,default=2);args=p.parse_args();torch.set_num_threads(args.threads);dev=torch.device(args.device);out=Path(args.out);out.mkdir(exist_ok=True);data=np.load(Path(args.zoo)/'zoo.npz');m=json.loads((Path(args.zoo)/'manifest.json').read_text());n=len(m['source']);W=torch.from_numpy(data['weights']).to(dev);I=torch.from_numpy(data['initial']).to(dev);mu,sd=o.normalize_stats(W[:n]);T=(W[:n]-mu)/sd;aux=W[n:];A=torch.tensor([r['a'] for r in m['source']],device=dev);AF=torch.tensor([r['family'] for r in m['auxiliary']],device=dev);AA=torch.tensor([r['a'] for r in m['auxiliary']],device=dev);shuf=torch.stack([o.shuffle(w,o.gen(9000+i,dev)) for i,w in enumerate(aux)]);rows=[]; timings={};
 for arm,aw in [('A2',aux),('B',aux),('C',shuf),('R',I[n:])]:
  net,secs=s.train('A2',args.seed,T,A,AF,AA,(aux-mu)/sd,600,150,dict_arm=arm,dict_aux=(aw-mu)/sd);timings[arm]=secs
  for a in o.VAL+o.TEST:
   w=o.generate(net,a,args.seed+20000+int(a*1000),dev)*sd+mu; scores=o.nmse(w,*o.evaluation(a,dev));
   for i,v in enumerate(scores): rows.append(dict(arm=arm,seed=args.seed,a=a,split='test' if a in o.TEST else 'val',sample=i,nmse=float(v)))
  print(arm,args.seed,secs,np.mean([r['nmse'] for r in rows if r['arm']==arm and r['split']=='test']),flush=True);torch.save(net.state_dict(),out/f'{arm}_{args.seed}.pt')
  with (out/f'metrics_{args.seed}.csv').open('w',newline='') as f: wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
 (out/f'timing_{args.seed}.json').write_text(json.dumps(timings,indent=2))
if __name__=='__main__':main()
