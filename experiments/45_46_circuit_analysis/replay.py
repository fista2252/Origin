import numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
for name in ('mlp','cnn'):
    with np.load(p/f'export_{name}.npz',allow_pickle=False) as m,np.load(p/f'probe_{name}.npz',allow_pickle=False) as d:
        y=np.maximum(d['x']@m['w'].T,0)@m['v']+m['b'];np.testing.assert_allclose(y,d['p'],atol=1e-10,rtol=1e-10);print(name,float(np.max(abs(y-d['p']))))
