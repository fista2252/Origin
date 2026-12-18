from pathlib import Path
import numpy as np
from span import logits
import json
p=Path(__file__).resolve().parent;out=[]
for f in sorted(p.glob('export_*.npz')):
 with np.load(f,allow_pickle=False) as m,np.load(p/f.name.replace('export','probe'),allow_pickle=False) as d:
  pred=logits(d['x'],(m['z'],float(m['c'])));np.testing.assert_allclose(pred,d['pred'],atol=1e-12,rtol=1e-12);out.append({'file':f.name,'max_abs_difference':float(np.max(abs(pred-d['pred'])))})
(p/'replay.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
