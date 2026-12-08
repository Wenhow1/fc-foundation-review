"""Use original outer predictions, and verify the exact B11 subject, fold and label."""
from pathlib import Path
import numpy as np,json
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
exec('def boot('+(D/'evaluate.py').read_text().split('def boot(',1)[1].split('with torch.inference_mode():',1)[0])
out={}
for task,n in [('asd',757),('ucla',171),('adhd',277)]:
    ref=json.loads((D/'eval/B11'/(task+'.private.json')).read_bytes())
    lookup={k:i for i,k in enumerate(ref['keys'])}
    for arm in ('E4','tangent'):
        root=D.parents[1]/'handoff/power-1205/task9/E4/train' if arm=='E4' else D/'tangent'
        paths=[root/task/(f'fold{f}/outer.private.json' if arm=='E4' else f'fold{f}.private.json') for f in range(5)]
        if not all(p.exists() for p in paths):continue
        keys=[];pred=[]
        for fold,p in enumerate(paths):
            r=json.loads(p.read_bytes())
            for k,label in zip(r['keys'],r['y'],strict=True):
                i=lookup[k]; assert ref['fold'][i]==fold and ref['y'][i]==label
            keys.extend(r['keys']);pred.extend(r['p'] if arm=='E4' else r['pred']['tangent'])
        expected=586 if task=='asd' and arm=='tangent' else n
        assert len(keys)==len(set(keys))==expected
        ix=[lookup[k] for k in keys]
        result=boot(*[np.asarray(ref[name])[ix] for name in ('y','fold','site')],[np.asarray(pred),np.asarray(ref['p'])[ix]])
        result.update(exact_fold_labels=True,full_roster=set(keys)==set(lookup))
        out[arm+'-'+task]=result
print(json.dumps(out,indent=2))
