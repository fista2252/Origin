"""Data-free synthetic probe construction, not private data reconstruction."""
import torch

def coverage(z):
 z=z-z.mean(0);g=z.T@z/len(z);return torch.linalg.slogdet(g+.05*torch.eye(g.shape[0],device=g.device))[1]/g.shape[0]

def synth(teacher,recipient,initial,mode):
 x=initial.detach().clone().requires_grad_(True);labels=torch.eye(5).repeat(len(x)//5,1);opt=torch.optim.Adam([x],lr=.08)
 for _ in range(40):
  opt.zero_grad();q=x.reshape(-1,8,8);tv=(q[:,1:]-q[:,:-1]).square().mean()+(q[:,:,1:]-q[:,:,:-1]).square().mean();loss=(teacher(x)-labels).square().mean()+.03*tv+.02*x.mean()
  if mode=='coverage':loss=loss-.02*coverage(recipient.body(x))
  loss.backward();opt.step()
  with torch.no_grad():x.clamp_(0,1)
 return x.detach().numpy()
