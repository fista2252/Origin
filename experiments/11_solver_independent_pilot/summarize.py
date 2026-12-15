from pathlib import Path
import pandas as pd,numpy as np,json
files=sorted(Path('.').glob('results_*_*.csv'));f=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
keys=['bank','family','group','task','support','method'];assert not f.duplicated(keys).any();assert len(f)==1728,(len(f),len(files));assert len(files)==12
f.to_csv('results.csv',index=False)
sources=[json.loads(Path(f'sources_{seed}_0.json').read_text())[0] for seed in (31003,32003,33003)];exports=[e for p in sorted(Path('.').glob('exports_*_*.json')) for e in json.loads(p.read_text())];assert len(exports)==3
Path('sources.json').write_text(json.dumps(sources,indent=2));Path('exports.json').write_text(json.dumps(exports,indent=2))
rows=[]
for (family,n,m),a in f.groupby(['family','support','method']):rows.append(dict(family=family,support=int(n),method=m,median_nmse=float(a.nmse.median()),mean_nmse=float(a.nmse.mean()),pass_count=int((a.nmse<.05).sum()),count=len(a),median_fit_ms=float(a.fit_ms.median()),exact_groups=int(pd.to_numeric(a.exact_group,errors='coerce').fillna(0).sum())))
pd.DataFrame(rows).to_csv('summary.csv',index=False)
p=f.pivot(index=['bank','family','group','task','support'],columns='method',values='nmse').reset_index();out={}
for n in (32,64):
 a=p[(p.support==n)&p.family.isin(['pair','triple'])];b=p[(p.support==n)&(p.family=='link')];c=p[(p.support==n)&(p.family=='asymmetric')];out[str(n)]=dict(main_poly_median=float(a.poly.median()),main_adaptive_median=float(a.adaptive.median()),main_delta=float(a.adaptive.median()-a.poly.median()),link_wins=int((b.adaptive<b.poly).sum()),asymmetric_wins=int((c.adaptive<c.poly).sum()),link_pass=int((b.adaptive<.05).sum()),asymmetric_pass=int((c.adaptive<.05).sum()),bank_medians=p[p.support==n].groupby('bank')[['adaptive','random_adaptive','unrelated_adaptive','raw_rbf']].median().to_dict(orient='index'))
Path('decision.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));print(pd.DataFrame(rows).pivot(index=['family','support'],columns='method',values='median_nmse').round(5).to_string());print(pd.DataFrame(rows).pivot(index=['family','support'],columns='method',values='pass_count').to_string());print('fit time:',f.groupby('method').fit_ms.median().round(2).to_dict());print('selection:',f[f.method=='adaptive'].groupby(['family','support','kind']).size().to_string())
