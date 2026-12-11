import copy,time,json,argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
class Net(nn.Module):
 def __init__(self,task):
  super().__init__();self.task=task;self.c1=nn.Conv2d(1,8,3,padding=1);self.c2=nn.Conv2d(8,16,3,padding=1);self.fc=nn.Linear(256,48);self.head=nn.Linear(48,{'cls':10,'box':4,'mask':256,'joint':14}[task])
 def features(self,x):
  x=F.max_pool2d(F.relu(self.c1(x)),2);x=F.max_pool2d(F.relu(self.c2(x)),2);return F.relu(self.fc(x.flatten(1)))
 def forward(self,x):
  z=self.head(self.features(x));return z.sigmoid() if self.task=='box' else (z[:,:10],z[:,10:].sigmoid()) if self.task=='joint' else z
def match(a,b):
 a=F.normalize(a.flatten(1),dim=1);b=F.normalize(b.flatten(1),dim=1);return torch.tensor(linear_sum_assignment(-(a@b.T).detach().cpu().numpy())[1])
@torch.no_grad()
def align(a,b):
 b=copy.deepcopy(b);p=match(a.c1.weight,b.c1.weight);b.c1.weight.copy_(b.c1.weight[p]);b.c1.bias.copy_(b.c1.bias[p]);b.c2.weight.copy_(b.c2.weight[:,p]);p=match(a.c2.weight,b.c2.weight);b.c2.weight.copy_(b.c2.weight[p]);b.c2.bias.copy_(b.c2.bias[p]);b.fc.weight.copy_(b.fc.weight.reshape(48,16,16)[:,p].reshape(48,256));p=match(a.fc.weight,b.fc.weight);b.fc.weight.copy_(b.fc.weight[p]);b.fc.bias.copy_(b.fc.bias[p]);b.head.weight.copy_(b.head.weight[:,p]);return b
class Union(nn.Module):
 def __init__(self,a,b):super().__init__();self.a=copy.deepcopy(a);self.b=copy.deepcopy(b)
 def forward(self,x):return self.a(x),self.b(x)
def union(a,b):return Union(a,b)
class Merge(nn.Module):
 def __init__(self,a,b,partial=False):
  super().__init__();self.trunk=copy.deepcopy(a);self.trunk.head=nn.Identity();self.cls=copy.deepcopy(a.head);self.box=copy.deepcopy(b.head);self.partial=partial
  with torch.no_grad():
   for k in ['c1'] if partial else ['c1','c2','fc']:
    for p,q in zip(getattr(self.trunk,k).parameters(),getattr(b,k).parameters()):p.mul_(.5).add_(q,alpha=.5)
  if partial:self.other=copy.deepcopy(b);self.other.c1=self.trunk.c1;self.box=nn.Identity()
 def forward(self,x):
  h=self.trunk.features(x);return self.cls(h),self.other(x) if self.partial else self.box(h).sigmoid()
def masks_to_boxes(m):
 m=m.reshape(-1,16,16)>.5;xs=m.any(1);ys=m.any(2);idx=torch.arange(16,device=m.device).expand(len(m),16);return torch.stack((torch.where(xs,idx,16).min(1).values,torch.where(ys,idx,16).min(1).values,torch.where(xs,idx+1,0).max(1).values,torch.where(ys,idx+1,0).max(1).values),1).float()/16
def iou(a,b):
 lo=torch.maximum(a[:,:2],b[:,:2]);hi=torch.minimum(a[:,2:],b[:,2:]);inter=(hi-lo).clamp(min=0).prod(1);return inter/((a[:,2:]-a[:,:2]).clamp(min=0).prod(1)+(b[:,2:]-b[:,:2]).clamp(min=0).prod(1)-inter).clamp(min=1e-8)
def dataset(ids,seed,repeat=2):
 d=load_digits();rng=np.random.default_rng(seed);X=[];Y=[];M=[]
 for i in np.repeat(ids,repeat):
  s=int(rng.integers(6,11));x,y=rng.integers(0,17-s,size=2);im=F.interpolate(torch.tensor(d.images[i],dtype=torch.float32)[None,None]/16,size=(s,s),mode='bilinear',align_corners=False)[0,0];canvas=torch.zeros(16,16);canvas[y:y+s,x:x+s]=im;M.append((canvas>.20).float());X.append((canvas+torch.tensor(rng.normal(0,.035,(16,16)),dtype=torch.float32)).clamp(0,1));Y.append(d.target[i])
 m=torch.stack(M);return torch.stack(X)[:,None],torch.tensor(Y),masks_to_boxes(m),m
def train(net,data,epochs,seed):
 opt=torch.optim.Adam(net.parameters(),lr=.003);x,y,b,m=data;rng=torch.Generator().manual_seed(seed)
 for ep in range(epochs):
  for idx in torch.randperm(len(x),generator=rng).split(128):
   out=net(x[idx]);task=net.task
   if task=='cls':loss=F.cross_entropy(out,y[idx])
   elif task=='box':loss=F.mse_loss(out,b[idx])*10
   elif task=='mask':loss=F.binary_cross_entropy_with_logits(out,m[idx].flatten(1),pos_weight=torch.tensor(3.))
   else:loss=F.cross_entropy(out[0],y[idx])+10*F.mse_loss(out[1],b[idx])
   opt.zero_grad();loss.backward();opt.step()
 return net
@torch.no_grad()
def evaluate(c,b,data):
 x,y,truth,_=data;correct=c.argmax(1)==y;v=iou(b,truth);return {'class_accuracy':correct.float().mean().item(),'mean_iou':v.mean().item(),'detection_at_50':(correct & (v>=.5)).float().mean().item(),'detection_at_75':(correct & (v>=.75)).float().mean().item()}
def count(net):return sum(p.numel() for p in net.parameters())
@torch.no_grad()
def assess(a,b,seg,joint,ind,early,rnd,test):
 x=test[0];results={}
 def add(n,c,box,p):results[n]={**evaluate(c,box,test),'parameters':p}
 def run(n,model):c,box=model(x);add(n,c,box,count(model))
 run('joint_trained',joint);run('parallel_specialists',union(a,b));run('parallel_independent',union(a,ind));run('random_localizer',union(a,rnd));run('early_localizer',union(a,early));add('classification_plus_segmentation',a(x),masks_to_boxes(seg(x).sigmoid()),count(a)+count(seg));add('three_expert_box_average',a(x),(b(x)+masks_to_boxes(seg(x).sigmoid()))/2,count(a)+count(b)+count(seg))
 for name,bb in [('shared_init',b),('independent',ind)]:
  run('naive_merge_'+name,Merge(a,bb));run('aligned_merge_'+name,Merge(a,align(a,bb)));run('first_layer_merge_'+name,Merge(a,align(a,bb),partial=True))
 return results
def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--epochs',type=int,default=12);args=p.parse_args();torch.set_num_threads(2);t=time.perf_counter();all=[];ids=np.arange(1797);tr,te=train_test_split(ids,test_size=.3,random_state=42,stratify=load_digits().target)
 for seed in range(args.seeds):
  torch.manual_seed(100+seed);train_data=dataset(tr,seed);test=dataset(te,1000+seed);a=Net('cls');initial=copy.deepcopy(a.state_dict())
  def same(task):
   n=Net(task);n.load_state_dict({k:v for k,v in initial.items() if not k.startswith('head')},strict=False);return n
  b=same('box');seg=same('mask');joint=same('joint');ind=Net('box');rnd=copy.deepcopy(b);early=copy.deepcopy(b)
  for n,ep in [(a,args.epochs),(b,args.epochs),(seg,args.epochs),(joint,args.epochs),(ind,args.epochs),(early,1)]:train(n,train_data,ep,seed)
  r=assess(a,b,seg,joint,ind,early,rnd,test);all.append(r);torch.save({'cls':a.state_dict(),'box':b.state_dict(),'mask':seg.state_dict(),'joint':joint.state_dict(),'independent_box':ind.state_dict(),'early_box':early.state_dict(),'random_box':rnd.state_dict()},f'weights_seed{seed}.pt');print('seed',seed,{k:round(v['detection_at_50'],3) for k,v in r.items()},flush=True)
  with open('results.json','w') as f:json.dump({'seeds':all,'seconds':time.perf_counter()-t,'epochs':args.epochs,'torch':torch.__version__},f,indent=2)
 print('seconds',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
