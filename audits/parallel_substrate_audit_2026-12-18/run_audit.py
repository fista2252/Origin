import numpy as np, json, hashlib, itertools, concurrent.futures, platform, time

def extra(i):
    rng=np.random.default_rng(99000+i)
    if i<5:
        q=rng.normal(size=128)*3; v=rng.normal(size=128); s=1/(1+np.exp(-q)); z=np.exp(q-q.max()); z=z/z.sum()
        return {"id":f"B-attention-{i+1}","group":"attention_semantics","max_abs_difference":float(np.max(np.abs(s*v-z*v))),"sigmoid_weight_sum":float(s.sum()),"softmax_weight_sum":float(z.sum()),"equivalent":bool(np.allclose(s*v,z*v,atol=1e-8))}
    if i<10:
        x=rng.uniform(-1,1,128); v=rng.uniform(-1,1,256); y=x*x
        D=lambda x:np.column_stack([x,np.sin(x),np.cos(x),np.ones_like(x)])
        b=np.linalg.lstsq(D(x),y,rcond=None)[0]
        return {"id":f"B-out-of-grammar-{i-4}","group":"out_of_grammar","test_mse":float(np.mean((D(v)@b-v*v)**2))}
    if i<15:
        n=[8,16,32,64,128][i-10]; x=rng.uniform(-1,1,n); y=2*x+3*np.sin(x)+rng.normal(0,.02,n)
        D=lambda x:np.column_stack([x,np.sin(x),x*x,np.cos(x),np.ones_like(x)])
        b=np.linalg.lstsq(D(x),y,rcond=None)[0]; v=np.linspace(-1,1,512)
        return {"id":f"B-sample-complexity-{i-9}","group":"sample_complexity","n_train":n,"test_mse":float(np.mean((D(v)@b-(2*v+3*np.sin(v)))**2))}
    d=2**(i-14)*64
    return {"id":f"A3-primitive-cost-{i-14}","group":"primitive_compute_accounting","trainable_params":0,"internal_state_scalars":d*d,"estimated_flops":2*d*d,"bytes_fp32":4*d*d}

def run(i):
    rng=np.random.default_rng(20261218+i)
    if i<5:
        a,b=rng.uniform(-3,3,2); x=rng.normal(size=256); lhs=a*b*x; wrong=(a+b)*x
        return {"id":f"C7-scale-{i+1}","group":"rewrite_semantics","correct_product_max_error":float(np.max(np.abs(lhs-a*(b*x)))),"wrong_additive_rule_max_error":float(np.max(np.abs(lhs-wrong))),"wrong_rule_pass":bool(np.allclose(lhs,wrong,atol=1e-10))}
    if i<10:
        edges=[(0,2),(1,2),(2,3)]; p=rng.permutation(4); m={k:int(p[k]) for k in range(4)}; e2=[(m[a],m[b]) for a,b in edges]
        def canon(es): return min(tuple(sorted((q.index(a),q.index(b)) for a,b in es)) for q in itertools.permutations(range(4)))
        return {"id":f"C5-alpha-{i-4}","group":"canonicalization","canonical_edges_equal":canon(edges)==canon(e2)}
    if i<15:
        p=np.sort(rng.uniform(-1,1,1024)); gaps=np.diff(p); j=int(np.argmax(gaps)); mid=float((p[j]+p[j+1])/2); half=float(gaps[j]/2); bump=lambda x:max(0.,1.-abs(x-mid)/half); mse=float(np.mean([bump(x)**2 for x in p]))
        return {"id":f"C6-fingerprint-{i-9}","group":"fingerprint_collision","fingerprint_mse":mse,"witness_output":float(bump(mid)),"misses_difference":bool(mse<1e-12 and bump(mid)>.99)}
    if i<20:
        n=2**(i-14)*128; tab=rng.normal(size=n).astype(np.float32)
        return {"id":f"A3-hidden-complexity-{i-14}","group":"primitive_accounting","trainable_params":0,"hidden_table_entries":n,"payload_bytes":int(tab.nbytes)}
    if i<25:
        xt=rng.uniform(-1,1,128); xv=rng.uniform(-1,1,256); xo=rng.uniform(1.2,2,256); D=lambda x:np.column_stack([x,np.sin(x),x*x,np.cos(x),np.ones_like(x)]); b=np.linalg.lstsq(D(xt),2*xt+3*np.sin(xt),rcond=None)[0]
        return {"id":f"B-discovery-{i-19}","group":"primitive_discovery","iid_mse":float(np.mean((D(xv)@b-(2*xv+3*np.sin(xv)))**2)),"ood_mse":float(np.mean((D(xo)@b-(2*xo+3*np.sin(xo)))**2)),"recovers_terms":bool(abs(b[0]-2)<1e-8 and abs(b[1]-3)<1e-8)}
    if i<30:
        x=np.linspace(-2,2,1001); y=2*x+3*np.sin(x); A=np.column_stack([x,np.sin(x)])@np.array([2.,3.]); B=np.column_stack([x,np.sin(x),np.zeros_like(x),np.zeros_like(x)])@np.array([2.,3.,0.,0.])
        return {"id":f"D-decoder-{i-24}","group":"cross_arch_decoder","both_exact":bool(np.allclose(A,y,atol=1e-12) and np.allclose(B,y,atol=1e-12))}
    return extra(i-30)

def main():
    t=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=30) as pool: rows=list(pool.map(run,range(50)))
    return {"python":platform.python_version(),"numpy":np.__version__,"workers":30,"experiments":len(rows),"elapsed_seconds":time.perf_counter()-t,"results":rows}
if __name__=="__main__": print(json.dumps(main(),sort_keys=True))
