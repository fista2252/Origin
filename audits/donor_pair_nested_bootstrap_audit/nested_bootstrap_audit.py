import argparse,csv,json,math
from pathlib import Path
GROUPS=["1-10","1-7","1-9","10-11","2-7","3-6","4-11","4-5","6-10","7-9","8-9","9-11"]
SEEDS=[40109,40111]
SUPPORTS=[32,64]
def rng(seed):
    state=seed&0xffffffff
    def draw():
        nonlocal state
        state=(state+0x6D2B79F5)&0xffffffff
        t=state
        t=((t^(t>>15))*(t|1))&0xffffffff
        t^=(t+(((t^(t>>7))*(t|61))&0xffffffff))&0xffffffff
        t&=0xffffffff
        t^=t>>14
        return (t&0xffffffff)/4294967296
    return draw
def quantile(v,q):
    v=sorted(v); p=(len(v)-1)*q; lo=math.floor(p); hi=math.ceil(p)
    return v[lo]+(v[hi]-v[lo])*(p-lo)
def bootstrap(matrix,support,nested,reps=50000):
    draw=rng(20261216+support); out=[]
    for _ in range(reps):
        sample=[]
        for _ in GROUPS:
            gi=min(int(draw()*len(GROUPS)),len(GROUPS)-1)
            if nested:
                for _ in SEEDS:
                    si=min(int(draw()*len(SEEDS)),len(SEEDS)-1)
                    sample.append(matrix[gi][si])
            else:
                sample.append(sum(matrix[gi])/len(SEEDS))
        out.append(sum(sample)/len(sample))
    return [quantile(out,.025),quantile(out,.975)]
def load(path):
    with path.open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    idx={(r["group"],int(r["seed"]),int(r["support"]),r["method"]):float(r["nmse"])
         for r in rows if r["family"]=="pair" and r["method"] in ("trained_compiler","opus_bayes")}
    matrices={}
    for n in SUPPORTS:
        matrices[n]=[[idx[(g,s,n,"trained_compiler")]-idx[(g,s,n,"opus_bayes")] for s in SEEDS] for g in GROUPS]
    return len(rows),matrices
def summary(m,n):
    gm=[sum(x)/2 for x in m]; z=sorted(gm)
    return {"mean_group_delta":sum(gm)/12,"median_group_delta":(z[5]+z[6])/2,
      "compiler_wins_out_of_24":sum(v<0 for row in m for v in row),
      "group_bootstrap_95":bootstrap(m,n,False),
      "nested_seed_sensitivity_95":bootstrap(m,n,True),
      "group_means":gm,"seed_deltas":m}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--csv",type=Path,default=Path(__file__).parents[2]/"experiments/09_donor_compiler/results.csv")
    p.add_argument("--out",type=Path); a=p.parse_args()
    count,mat=load(a.csv)
    result={"source_csv_blob_sha":"fe6b45bf3b56f819ba167a3fce6d0dc04f94157d","rows":count,
      "groups":GROUPS,"task_seeds":SEEDS,"donor_banks":1,"bootstrap_replicates":50000,
      "base_seed":20261216,"rng":"uint32 Mulberry32; seed=base_seed+support",
      "delta":"trained_compiler NMSE minus opus_bayes NMSE",
      "conditions":{str(n):summary(mat[n],n) for n in SUPPORTS}}
    s=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if a.out:a.out.write_text(s,encoding="utf-8")
    print(s)
if __name__=="__main__":main()
