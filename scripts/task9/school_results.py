from pathlib import Path
import json,numpy as np
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
exec('def boot('+(D/'evaluate.py').read_text().split('def boot(',1)[1].split('with torch.inference_mode():',1)[0])
def read(p):return json.loads(p.read_bytes())
results={}
for t in ('ucla','asd','adhd'):
 ref=read(D/'paired-ref'/(t+'.private.json'));lookup={k:i for i,k in enumerate(ref['keys'])}
 for arm in ('E4','tangent'):
    files=[(D/'E4/train'/t/f'fold{k}/outer.private.json' if arm=='E4' else D/'tangent'/t/f'fold{k}.private.json') for k in range(5)]
    if not all(f.exists() for f in files):continue
    rows=list(map(read,files));keys=sum([r['keys'] for r in rows],[]);ix=np.array([lookup[k] for k in keys]);y=np.array(ref['y'])[ix];fold=np.array(ref['fold'])[ix];site=np.array(ref['sites'])[ix]
    assert np.array_equal(y,sum([r['y'] for r in rows],[])) and len(set(keys))==len(keys)
    if arm=='tangent':
        p,baseline=[np.array(sum([r['pred'][n] for r in rows],[])) for n in ('tangent','pearson')]
    else:
        p=np.array(sum([r['p'] for r in rows],[]));baseline=np.array(ref['pred']['b_B11'])[ix]
    rec=boot(y,fold,site,[p,baseline]);rec['reference_auc']=float(rec['auc']-rec['delta'][0]);rec['reference_acc']=float(rec['acc']-rec['delta'][1])
    if arm=='E4':rec['best_epochs']=[r['epoch'] for r in rows]
    results[arm+'-'+t]=rec
print(json.dumps(results))
