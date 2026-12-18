from pathlib import Path
import numpy as np,torch
p=Path(__file__).resolve().parent
with np.load(p/'probe.npz',allow_pickle=False) as d:
 m=torch.jit.load(str(p/'model.pt'),map_location='cpu').eval()
 with torch.no_grad():a=m(torch.from_numpy(d['x'])).numpy()
 np.testing.assert_allclose(a,d['pred'],atol=3e-5,rtol=3e-5)
 print('max absolute difference',float(np.max(abs(a-d['pred']))))
