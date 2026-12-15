from pathlib import Path
import numpy as np
import json
p=Path(__file__).resolve().parent;out=[]
for f in sorted(p.glob('export_*.npz')):
 with np.load(f,allow_pickle=False) as m,np.load(p/f.name.replace('export','probe'),allow_pickle=False) as d:
  x=(d['x']-m['xmu'])/m['xsd'];z=np.maximum(x@m['a'].T+m['c'],0);z=np.c_[(z-m['mu'])/m['sd'],np.ones(len(x))];pred=z@m['w'];np.testing.assert_allclose(pred,d['pred'],atol=1e-12,rtol=1e-12);out.append({'file':f.name,'max_abs_difference':float(np.max(abs(pred-d['pred']))),'reference_relative_mse':float(np.mean((pred-d['ref'])**2)/np.mean(d['ref']**2))})
(p/'replay.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
