import torch, numpy as np, json, time
from stitch import *
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.optimize import linear_sum_assignment
from pathlib import Path

def train_net(x,y,kind,seed):
 torch.manual_seed(seed); net=Net([10,2,2][kind]); opt=torch.optim.Adam(net.parameters(),lr=.008); lab=[y,y%2,(y>=5).long()][kind]
 for ep in range(25):
  for idx in torch.randperm(len(x)).split(128):
   opt.zero_grad(); F.cross_entropy(net(x[idx]),lab[idx]).backward(); opt.step()
 return net.eval()
def main():
 torch.set_num_threads(2); start=time.perf_counter(); d=load_digits(); x=torch.tensor(d.images[:,None]/16,dtype=torch.float32); y=torch.tensor(d.target); train,other=train_test_split(np.arange(len(x)),train_size=1000,stratify=d.target,random_state=17); cal,test=train_test_split(other,train_size=300,stratify=d.target[other],random_state=18)
 rows=[]; zoo_records=[]
 for zoo in range(2):
  nets=[train_net(x[train],y[train],i%3,1000*zoo+i+11) for i in range(24)]; desc=torch.stack([n.descriptor() for n in nets]); tr,te=pair_split(18,6); torch.save({'nets':[n.state_dict() for n in nets],'kinds':[i%3 for i in range(24)],'train':train,'cal':cal,'test':test},f'zoo{zoo}.pt')
  with torch.no_grad():
   c=[n.features(x[cal]) for n in nets]; h=[n.features(x[test]) for n in nets]; torch.manual_seed(991+zoo); probes=torch.rand(512,1,8,8); p=[n.features(probes) for n in nets]; a=torch.stack([fit_adapter(c[i],c[j]) for i,j in tr]); tr_idx=torch.tensor(tr); te_idx=torch.tensor(te); target=torch.stack([fit_adapter(c[i],c[j]) for i,j in te]);
   def label(j): return [y[test],y[test]%2,(y[test]>=5).long()][j%3]
   @torch.no_grad()
   def record(method,i,j,ad,seed=-1):
    feat=apply_adapter(h[i],ad); logits=nets[j].head(feat.flatten(1)); acc=float((logits.argmax(1)==label(j)).float().mean()); err=float((feat-h[j]).square().mean()/h[j].var().clamp_min(1e-8)); rows.append(dict(zoo=zoo,seed=seed,method=method,source=i,target=j,target_kind=j%3,accuracy=acc,feature_nmse=err))
   for k,(i,j) in enumerate(te):
    eye=torch.cat([torch.eye(12),torch.zeros(12,1)],1); record('identity',i,j,eye); torch.manual_seed(444+i*24+j); record('random',i,j,torch.randn(12,13)*.15); record('calibration_ridge',i,j,target[k]); record('synthetic_probe_ridge',i,j,fit_adapter(p[i],p[j]));
    s,t=desc[i],desc[j]; cos=F.normalize(t[:,:9],dim=1)@F.normalize(s[:,:9],dim=1).T; rr,cc=linear_sum_assignment(-cos.numpy()); perm=torch.zeros(12,13); perm[rr,cc]=1; record('filter_permutation',i,j,perm)
    w=torch.linalg.solve(s[:,:9]@s[:,:9].T+.01*torch.eye(12),s[:,:9]@t[:,:9].T).T; record('filter_ridge',i,j,torch.cat([w,(t[:,9]-w@s[:,9])[:,None]],1));
    sig=lambda z: torch.sort(z.norm(dim=-1),dim=-1).values
    distances=(sig(desc[tr_idx[:,0]])-sig(s)).square().mean(-1)+(sig(desc[tr_idx[:,1]])-sig(t)).square().mean(-1); idx=int(distances.argmin()); u,v=tr[idx];
    def align(new,old):
     r,q=linear_sum_assignment(-(F.normalize(new,dim=-1)@F.normalize(old,dim=-1).T).numpy()); return torch.tensor(q)
    si,ti=align(s,desc[u]),align(t,desc[v]); donor=a[idx]; record('nearest_adapter_aligned',i,j,torch.cat([donor[ti][:,si],donor[ti,-1,None]],1));
    orig=float((nets[j](x[test]).argmax(1)==label(j)).float().mean()); rows.append(dict(zoo=zoo,seed=-1,method='original_target',source=i,target=j,target_kind=j%3,accuracy=orig,feature_nmse=0.))
   zoo_records.append({'zoo':zoo,'source_accuracy':[float((n(x[test]).argmax(1)==label(i)).float().mean()) for i,n in enumerate(nets)],'train_pairs':len(tr),'test_pairs':len(te)})
  print('zoo trained',zoo,flush=True)
  for seed in range(3):
   for mode in ['real','shuffled']:
    torch.manual_seed(seed+123); g=Hyper(); params=sum(v.numel() for v in g.parameters()); opt=torch.optim.AdamW(g.parameters(),lr=.002); labels=a if mode=='real' else a[torch.randperm(len(a))];
    for step in range(500):
     b=torch.randint(len(tr),(16,)); ids=tr_idx[b]; pred=g(desc[ids[:,0]],desc[ids[:,1]]); loss=F.mse_loss(pred,labels[b]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
     pred=g(desc[te_idx[:,0]],desc[te_idx[:,1]]);
     for k,(i,j) in enumerate(te): record('hyper_'+mode,i,j,pred[k],seed)
    print('zoo',zoo,'seed',seed,mode,'loss',float(loss.detach()),flush=True)
    if mode=='real': torch.save(g.state_dict(),f'hyper_z{zoo}_s{seed}.pt')
  Path('results.json').write_text(json.dumps({'rows':rows,'zoo':zoo_records,'generator_params':params,'torch':torch.__version__,'device':'cpu','elapsed_seconds':time.perf_counter()-start},indent=2))
 print('done',time.perf_counter()-start)
if __name__=='__main__': main()
