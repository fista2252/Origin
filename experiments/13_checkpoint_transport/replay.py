import numpy as np,sys
from transport import features
from pathlib import Path
p=Path(__file__).resolve().parent
for h in (0,64):
 with np.load(p/f'export_{h}.npz',allow_pickle=False) as m,np.load(p/f'probe_{h}.npz',allow_pickle=False) as d:
  pred=features(d['x'],m['W'],m['b'])@m['coef'];np.testing.assert_allclose(pred,d['pred'],atol=1e-12,rtol=1e-12);print(h, 'max discrepancy',np.max(abs(pred-d['pred'])))
