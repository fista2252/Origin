from pathlib import Path
import numpy as np
for f in sorted(Path(__file__).resolve().parent.glob('export_*.npz')):
    with np.load(f,allow_pickle=False) as d:
        q=np.maximum(d['x']@d['w'].T,0)@d['v']+d['b']
        np.testing.assert_allclose(q,d['p'],rtol=1e-10,atol=1e-10)
        print(f.name,float(np.max(abs(q-d['p']))))
