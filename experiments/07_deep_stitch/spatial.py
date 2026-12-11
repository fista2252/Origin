import sys,itertools,json,time
from run import *
def patch(x): return F.unfold(x,3,padding=1).reshape(x.shape[0],x.shape[1]*9,*x.shape[-2:])
@torch.no_grad()
def main(zoo):
 torch.set_num_threads(1); start=time.perf_counter(); d=load_digits(); x=torch.tensor(d.images[:,None]/16,dtype=torch.float32); y=torch.tensor(d.target); trainidx,testidx=train_test_split(np.arange(len(x)),test_size=.25,random_state=42,stratify=y); trainidx,calidx=train_test_split(trainidx,test_size=.23,random_state=43,stratify=y[trainidx]); data={'real':x[calidx],'uniform':probes(100+zoo)['uniform'],'test':x[testidx]}; models={}; rows=[]
 ck=torch.load(f'zoo_{zoo}.pt',weights_only=True)
 for a,t in itertools.product(range(3),range(3)):
  m=Net(a,10 if t==0 else 2); m.load_state_dict(ck[str((a,t))]); models[a,t]=m.eval()
 acts={(k,kind):m.features(v,1) for k,m in models.items() for kind,v in data.items()}; patches={k:patch(v) for k,v in acts.items()}
 for (ka,ma),(kb,mb) in itertools.permutations(models.items(),2):
  if ka[0]==kb[0]:continue
  target=labels(y[testidx],kb[1]); xt=patches[ka,'test']
  for kind in ['uniform','real']:
   w=fit(patches[ka,kind],acts[kb,kind]); pred=mb.tail(apply(xt,w),1); rows.append(dict(zoo=zoo,source_arch=ka[0],source_task=ka[1],target_arch=kb[0],target_task=kb[1],method=kind,accuracy=(pred.argmax(1)==target).float().mean().item(),params=w[0].numel()+w[1].numel()))
 with open(f'spatial_{zoo}.json','w') as f:json.dump({'seconds':time.perf_counter()-start,'rows':rows},f,indent=2)
 print(zoo,time.perf_counter()-start,{m:np.mean([v['accuracy'] for v in rows if v['method']==m]) for m in ['uniform','real']})
if __name__=='__main__':main(int(sys.argv[1]))
