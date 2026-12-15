import torch,numpy as np,json,hashlib
from pathlib import Path
torch.set_num_threads(2)
for e in json.loads(Path('exports.json').read_text()):
 p=Path('exports')/f"{e['bank']}.pt";assert hashlib.sha256(p.read_bytes()).hexdigest()==e['sha256'];d=np.load(p.with_suffix('.npz'));m=torch.jit.load(str(p));v=m(torch.from_numpy(d['x'])).detach().numpy();np.testing.assert_allclose(v,d['pred'],rtol=1e-4,atol=1e-4);print(e['bank'],e['kind'],e['params'],float(np.max(abs(v-d['pred']))))
