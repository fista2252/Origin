from pathlib import Path
import numpy as np,json
from trajectory import predictor
P=Path(__file__).resolve().parent
rows=[]
for name in ('digits','cancer','diabetes'):
    with np.load(P/f'export_{name}.npz',allow_pickle=False) as m,np.load(P/f'probe_{name}.npz',allow_pickle=False) as d:
        p=predictor(m['weights'],d['x']);np.testing.assert_allclose(p,d['pred'],rtol=1e-12,atol=1e-12);rows.append(dict(dataset=name,max_abs=float(np.max(abs(p-d['pred'])))))
(P/'replay.json').write_text(json.dumps(rows,indent=2)+'\n');print(rows)
