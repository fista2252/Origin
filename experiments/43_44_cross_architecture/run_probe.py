from run import *
from probe import synth,coverage

def main(seed):
 d=load_digits();x=d.data.astype(np.float32)/16;y=d.target;pool,query=train_test_split(np.arange(len(y)),test_size=.3,random_state=seed,stratify=y);old=pool[y[pool]<5];new=pool[y[pool]>=5];q=query[y[query]>=5];r=np.random.default_rng(seed);support=np.concatenate([r.choice(new[y[new]==c],20,replace=False) for c in range(5,10)]);remain=np.setdiff1d(new,support);ys=np.eye(5)[y[support]-5];models={};rows=[]
 for i,k in enumerate(('mlp','cnn')):
  torch.manual_seed(seed+i);models[k]=fit(Net(k),x[old],y[old],35,seed+i)
 for donor,rec in (('cnn','mlp'),('mlp','cnn')):
  a,b=models[donor],models[rec];w=ridge(feat(a,x[support]),ys);teacher=Export(a,w).eval();teacher.requires_grad_(False);b.requires_grad_(False);tq=logits(teacher,x[q]);bq=feat(b,x[q]);initial=torch.tensor(np.random.default_rng(seed+123).uniform(0,1,(200,64)),dtype=torch.float32)
  def row(method,p,ms=0,rank=None):rows.append(dict(seed=seed,donor=donor,recipient=rec,method=method,acc=float(balanced_accuracy_score(y[q]-5,p.argmax(1))),teacher_mse=float(np.mean((p-tq)**2)),agreement=float(np.mean(p.argmax(1)==tq.argmax(1))),total_ms=ms,effective_rank=rank))
  for method in ('noise','teacher_only','coverage','old','new_unlabeled'):
   begin=time.perf_counter();u=initial.numpy() if method=='noise' else (synth(teacher,b,initial,method) if method in ('teacher_only','coverage') else x[np.random.default_rng(seed+44).choice(old if method=='old' else remain,200,replace=False)])
   z=feat(b,u);v=logits(teacher,u);ww=ridge(z,v);ms=(time.perf_counter()-begin)*1000;s=np.linalg.svd(z-z.mean(0),compute_uv=False)**2;s=s/max(s.sum(),1e-12);rank=float(np.exp(-np.sum(s*np.log(np.maximum(s,1e-12)))));row(method,predict(bq,ww),ms,rank)
   if seed==5201 and donor=='cnn' and method=='coverage':
    e=Export(b,ww).eval();torch.jit.trace(e,torch.zeros(4,64)).save(str(P/'probe_model.pt'));np.savez_compressed(P/'probe_check.npz',x=x[q],y=y[q]-5,pred=predict(bq,ww))
  row('teacher',tq);row('supervised_ridge',predict(bq,ridge(feat(b,x[support]),ys)));row('raw_rbf',kernel(x[support],ys,x[q]))
 with (P/f'probe_rows_{seed}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(seed,len(rows),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
