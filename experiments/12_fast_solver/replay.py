from pathlib import Path
import numpy as np, torch, json
if __name__=='__main__':
 torch.set_num_threads(2)
 root=Path(__file__).resolve().parent
 rows=[]
 for p in sorted((root/'exports').glob('*.pt')):
  with np.load(p.with_suffix('.npz'),allow_pickle=False) as d:
   model=torch.jit.load(str(p),map_location='cpu').eval()
   with torch.inference_mode(): actual=model(torch.from_numpy(d['x'])).numpy()
   np.testing.assert_allclose(actual,d['pred'],rtol=1e-5,atol=5e-6)
   rows.append({'bank':int(p.stem),'max_abs_difference':float(np.max(abs(actual-d['pred']))),'nmse':float(np.mean((actual-d['y'])**2)/d['y'].var())})
 print(json.dumps(rows,indent=2));(root/'replay_results.json').write_text(json.dumps(rows,indent=2)+'\n')
