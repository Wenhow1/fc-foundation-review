from pathlib import Path
import csv,json,numpy as np
from collections import defaultdict
from sklearn.metrics import roc_auc_score
root=Path('/root/autodl-tmp/fc/runs')
d=root/'task6-dev20-full'
site={r['key']:r['site'] for r in json.loads((root/'task30/private/asd.json').read_text())}
rows=[r for r in csv.DictReader((d/'results/asd/private/predictions.csv').open()) if r['source']=='outer_test' and r['fusion']=='R']
assert len(rows)==len({r['person'] for r in rows})==757
sites=defaultdict(list); folds=defaultdict(list);groups=defaultdict(list)
for r in rows:
 v=(int(r['y']),float(r['probability']));s=site[r['person']];f=int(r['fold'])
 sites[s].append(v);groups[f,s].append(v);folds[f].append(v)
def paircount(vals):
 y,p=np.array(vals).T
 n=int(y.sum())*(len(y)-int(y.sum()))
 return (n*roc_auc_score(y,p) if n else 0,n)
ans=[]
for f in sorted(folds):
 vals=[paircount(a) for (fold,s),a in groups.items() if fold==f];x,n=np.sum(vals,axis=0);_,n0=paircount(folds[f]);ans.append(dict(fold=f,comparable_pairs=int(n),same_site_auc=x/n,all_pairs=int(n0)))
rr=[]
for s,a in sorted(sites.items()):
 y,p=np.array(a).T
 if len(a)>=20:rr.append(dict(site=s,n=len(y),cases=int(y.sum()),correct=int(sum((p>=.5)==y)),acc=float(np.mean((p>=.5)==y))))
print(json.dumps(dict(same_site_by_fold=ans,site_n20=rr),indent=2))
