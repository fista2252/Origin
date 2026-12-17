import tempfile, unittest
from pathlib import Path
from audit import audit
class AuditTest(unittest.TestCase):
 def test_gate_and_missing_seed(self):
  rows=['seed,dataset,arch,k,method,accuracy,logit_nmse']
  for method,nmse,acc in [('isotropic',1,.90),('random_prior',1,.90),('weight_full',.8,.895),('real',.1,.90)]:
   for seed in ('6201','6207','6213','6219'): rows.append(f'{seed},toy,mlp,32,{method},{acc},{nmse}')
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'r.csv'; p.write_text('\n'.join(rows)+'\n')
   self.assertTrue(audit(p)['overall_frozen_gate_pass'])
   p.write_text('\n'.join(rows[:-1])+'\n')
   with self.assertRaises(ValueError): audit(p)
if __name__=='__main__': unittest.main()