"""Compare patients with controls at the same ADHD recruiting site within the same held-out fold."""
from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT=Path('/root/autodl-tmp/fc/runs')
JOB=ROOT/'task6-dev20-full'
r=json.loads((JOB/'manifest.json').read_text())['tasks']['adhd']
assert len(r)==416
keys=[a['key'] for a in r]
y=np.array([a['y'] for a in r]); folds=np.array([a['fold'] for a in r])
mapping={a['key']:a['site'] for a in json.loads((ROOT/'task30/private/adhd.json').read_text())}
sites=np.array([mapping[k] for k in keys]); nviews=np.array([len(a['atlases']) for a in r])
groups={s:dict(n=int(sum(sites==s)),cases=int(sum(y[sites==s])),atlas_counts=sorted(set(nviews[sites==s].tolist()))) for s in set(sites)}
out={}
def matched(p):
    assert set(p)==set(keys)
    score=np.array([p[k] for k in keys]);summary=[]
    for fold in range(5):
        weighted=total=0
        for s in sorted(groups):
            use=(sites==s)&(folds==fold);pos=int(sum(y[use]));pairs=pos*(int(sum(use))-pos)
            if pairs:
                total+=pairs;weighted+=pairs*roc_auc_score(y[use],score[use])
        summary.append(weighted/total)
    return float(np.mean(summary))
for name,d in [('clean_R',JOB),('abcd_R',ROOT/'task6-dev20-abcd-full')]:
    with (d/'results/adhd/private/predictions.csv').open() as f:
        p={a['person']:float(a['probability']) for a in csv.DictReader(f) if a['source']=='outer_test' and a['fusion']=='R'}
    out[name]=matched(p)
for arm in ['raw_FC','Clean_full_H1']:
    p={}
    for f in range(5):
        a=json.loads((JOB/'primary-diagnostic/adhd'/arm/f'fold{f}.private.json').read_text())
        p.update(zip(a['people'],a['p']))
    out[arm+'_Power264']=matched(p)
print(json.dumps(dict(sites=groups,within_site_pair_auc=out),indent=2))
