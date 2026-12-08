from pathlib import Path
import json,numpy as np
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
exec('def boot('+ (D/'evaluate.py').read_text().split('def boot(',1)[1].split('with torch.inference_mode():',1)[0])
out={}
for t in ('asd','adhd','ucla'):
 d=json.loads((D.parent/'task7-l'/(t+'.private.json')).read_bytes());y,fold,site=map(np.asarray,(d['y'],d['fold'],d['sites']))
 for key in ('B11','random','raw'):
    out[key,t]=boot(y,fold,site,[np.asarray(d['pred']['b_'+key]),np.asarray(d['pred']['b_B11'])])
(D/'baselines.json').write_text(json.dumps({k:{t:out[k,t] for t in ('asd','adhd','ucla')} for k in ('B11','random','raw')}))
