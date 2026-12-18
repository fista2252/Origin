"""Regenerate the local donor caches used by the independent-population pilot."""
from pathlib import Path
import torch
from run import train
if __name__=='__main__':
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 dest=Path(__file__).resolve().parent.parent/'origin_solver_pilot';dest.mkdir(exist_ok=True)
 for seed in (31003,32003,33003):
  path=dest/f'bank_{seed}.pt'
  if path.exists():continue
  bank,rand,mu,sd,info=train(seed)
  torch.save(dict(bank=bank.state_dict(),rand=rand.state_dict(),mu=mu,sd=sd,info=info),path)
