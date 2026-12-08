"""Recover the designated single-atlas score exactly when the saved P has only two inputs."""
import os,sys,json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
exec('def boot('+(D/'evaluate.py').read_text().split('def boot(',1)[1].split('with torch.inference_mode():',1)[0])
def read(p):return json.loads(p.read_bytes())
T=D.parent/'task7-stable';is_auto=str(D).startswith('/root/')
base=T/'train/design-region-v1/design-clean/stable'
for tag,seed,arm in ([('B13',13,'full-b16-w0.1')] if is_auto else [('C2',11,'noSim-b16-w0'),('B12',12,'full-b16-w0.1')]):
 d=base/f'seed-{seed}/tanh'/arm/'development';sha=read(d/'complete.json')['checkpoint'];dest=D/'early'/tag;dest.mkdir(parents=True,exist_ok=True)
 for t,atlas in [('asd','CC200'),('ucla','Power264')]:
    ref=read((D.parent/'task7-l' if is_auto else D/'paired-ref')/(t+'.private.json'))
    src=D.parent/'task7-j/native-results'/sha/'trained';p=read(src/(t+'-native.private.json'));r=read(src/(t+'-native-summary.json'))
    rows=read(d/'manifest.json')['tasks'][t];assert [x['key'] for x in rows]==p['keys']==ref['keys'];assert p['fold']==ref['fold'] and p['y']==ref['y']
    score=[]
    for j,x in enumerate(rows):
        first=next(a for a in r['rank'][x['fold']] if a in x['atlases'])
        want=atlas if atlas in x['atlases'] else 'AAL116'
        assert len(x['atlases']) in (1,2)
        score.append(p['p'][j] if want==first else 2*p['P'][j]-p['p'][j])
    result=boot(np.array(p['y']),np.array(p['fold']),np.array(p['sites']),[np.array(score),np.array(ref['pred']['b_B11'])])
    (dest/(t+'.json')).write_text(json.dumps(result))
