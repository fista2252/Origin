"""Exploratory follow-up (not preregistered). Fixed synthetic prior and residual scale."""
from stitch import *
from sklearn.datasets import load_digits
import time,json
from pathlib import Path

def main():
 torch.set_num_threads(2); start=time.perf_counter(); d=load_digits(); x=torch.tensor(d.images[:,None]/16,dtype=torch.float32); y=torch.tensor(d.target); rows=[]
 for zoo in range(2):
  saved=torch.load(f'zoo{zoo}.pt',weights_only=False); nets=[]
  for state,k in zip(saved['nets'],saved['kinds']):
   n=Net([10,2,2][k]); n.load_state_dict(state); nets.append(n.eval())
  cal,test=saved['cal'],saved['test']; desc=torch.stack([n.descriptor() for n in nets]); tr,te=pair_split(18,6); pairs=tr+te; ids=torch.tensor(pairs); torch.manual_seed(991+zoo)
  with torch.no_grad():
   probes=torch.rand(512,1,8,8); p=[n.features(probes) for n in nets]; c=[n.features(x[cal]) for n in nets]; h=[n.features(x[test]) for n in nets]; base=torch.stack([fit_adapter(p[i],p[j]) for i,j in pairs]); a=torch.stack([fit_adapter(c[i],c[j]) for i,j in tr]);
   # Alternate generic probes, no digit images: sparse smooth patterns + iid uniform.
   torch.manual_seed(377+zoo); smooth=F.interpolate(torch.rand(512,1,3,3),size=(8,8),mode='bilinear',align_corners=False); smooth=(smooth-.4).clamp_min(0)*1.6; probes2=torch.cat([probes,smooth],0); p2=[n.features(probes2) for n in nets]
   def record(method,k,ad,seed=-1):
    i,j=te[k]; f=apply_adapter(h[i],ad); label=[y[test],y[test]%2,(y[test]>=5).long()][j%3]; acc=float((nets[j].head(f.flatten(1)).argmax(1)==label).float().mean()); err=float((f-h[j]).square().mean()/h[j].var().clamp_min(1e-8)); rows.append(dict(zoo=zoo,seed=seed,method=method,source=i,target=j,target_kind=j%3,accuracy=acc,feature_nmse=err))
   for k,(i,j) in enumerate(te):record('mixed_synthetic_probe',k,fit_adapter(p2[i],p2[j]))
  for seed in range(3):
   torch.manual_seed(seed+123); g=Hyper(); opt=torch.optim.AdamW(g.parameters(),lr=.002)
   for step in range(500):
    b=torch.randint(len(tr),(16,)); ind=ids[b]; pred=base[b]+g(desc[ind[:,0]],desc[ind[:,1]]); loss=F.mse_loss(pred,a[b]); opt.zero_grad(); loss.backward(); opt.step()
   with torch.no_grad():
    pred=g(desc[ids[len(tr):,0]],desc[ids[len(tr):,1]])
    for k in range(len(te)):
     record('residual_full',k,base[len(tr)+k]+pred[k],seed); record('residual_quarter',k,base[len(tr)+k]+.25*pred[k],seed)
   print(zoo,seed,float(loss.detach()),flush=True)
 Path('hybrid_results.json').write_text(json.dumps({'rows':rows,'elapsed_seconds':time.perf_counter()-start},indent=2))
if __name__=='__main__':main()
