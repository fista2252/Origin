import copy,time,json,os
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from vision import Net,dataset,train,evaluate,count
class Shared(nn.Module):
 def __init__(self,a,b):
  super().__init__();self.trunk=copy.deepcopy(a);self.trunk.head=nn.Identity();self.cls=copy.deepcopy(a.head);self.box=copy.deepcopy(b.head)
 def forward(self,x):
  h=self.trunk.features(x);return self.cls(h),self.box(h).sigmoid()
def assemble(a,b):
 for k,v in a.state_dict().items():
  if not k.startswith('head') and not torch.equal(v,b.state_dict()[k]):raise ValueError('Trunks must match')
 return Shared(a,b)
def from_trunk(base,task):
 n=Net(task);n.load_state_dict({k:v for k,v in base.state_dict().items() if not k.startswith('head')},strict=False)
 for name,p in n.named_parameters():p.requires_grad_(name.startswith('head'))
 return n
def main():
 torch.set_num_threads(2);t=time.perf_counter();results=[];tr,te=train_test_split(np.arange(1797),test_size=.3,random_state=42,stratify=load_digits().target)
 prior=json.load(open("extension_results.json")) if os.path.exists("extension_results.json") else {"seeds":[],"seconds":0};results=prior["seeds"]
 for seed in range(len(results),3):
  torch.manual_seed(600+seed);trd=dataset(tr,seed);ted=dataset(te,1000+seed);weights=torch.load(f'weights_seed{seed}.pt',weights_only=True);out={}
  def assess(n,model):
   with torch.no_grad():c,b=model(ted[0]);out[n]={**evaluate(c,b,ted),'parameters':count(model)}
  joint=Net('joint');joint.load_state_dict(weights['joint']);train(joint,trd,12,seed+100);assess('joint_24_epochs',joint)
  wide=Net('joint');wide.fc=nn.Linear(256,96);wide.head=nn.Linear(96,14);train(wide,trd,24,seed);assess('wide_joint_24_epochs',wide)
  for source,task,key in [('segmentation','mask','mask'),('recognition','cls','cls'),('localization','box','box'),('random','box','random_box')]:
   base=Net(task);base.load_state_dict(weights[key]);a=from_trunk(base,'cls');b=from_trunk(base,'box');train(a,trd,24,seed);train(b,trd,24,seed);combined=assemble(a,b);assess('shared_'+source,combined);torch.save(combined.state_dict(),f'shared_{source}_{seed}.pt')
  results.append(out); print('seed',seed,{k:round(v['detection_at_50'],3) for k,v in out.items()},flush=True)
  json.dump({'seeds':results,'seconds':prior['seconds']+time.perf_counter()-t},open('extension_results.json','w'),indent=2)
 print('seconds',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
