import sys, csv
from collections import defaultdict
from statistics import mean
R = list(csv.DictReader(open(sys.argv[1])))
print(len(R), sorted({r["seed"] for r in R}))
# per (fam,n,lib,meth,seed) mean
acc = defaultdict(list)
for r in R: acc[(r["family"],int(r["n"]),r["library"],r["method"],r["seed"])].append(float(r["auc"]))
ps = {k: mean(v) for k,v in acc.items()}
seeds = sorted({k[4] for k in ps}); NS = sorted({k[1] for k in ps})
libs = ["same16","same32","same64","c100_16","svhn_16","same16+c100_16","same16+svhn_16","mix32","mix64"]
def m(f,n,l,me): v=[ps[(f,n,l,me,s)] for s in seeds if (f,n,l,me,s) in ps]; return mean(v) if v else None
print("methods:", sorted({r['method'] for r in R}), "libs:", sorted({r['library'] for r in R}))
for f in "AB":
  for me in ["dense_logit","feat_probe"]:
    print(f"\n== {f} {me}   n=" + " ".join(f"{n:>6}" for n in NS))
    for l in libs: print(f"{l:16s}", " ".join(f"{m(f,n,l,me):6.3f}" if m(f,n,l,me) is not None else "   -  " for n in NS))
  sl = [k for k in ps if k[3]=="scratch"][0][2]
  print(f"{'scratch':16s}", " ".join(f"{m(f,n,sl,'scratch'):6.3f}" for n in NS))
def diff(f,me,a,b):
  out=[]
  for n in NS:
    d=[ps[(f,n,a,me,s)]-ps[(f,n,b,me,s)] for s in seeds]
    out.append(f"{mean(d):+.3f}[{min(d):+.3f},{max(d):+.3f}]")
  return "  ".join(out)
print("\nPaired diffs per n (mean [min,max] over 4 seeds), n=",NS)
for f in "AB":
  for me in ["dense_logit","feat_probe"]:
    for a,b in [("mix32","same32"),("mix32","same64"),("mix64","same64"),("same64","same16"),("same16+c100_16","same32"),("same16+svhn_16","same32")]:
      print(f"{f} {me:11s} {a:15s}-{b:7s} {diff(f,me,a,b)}")
