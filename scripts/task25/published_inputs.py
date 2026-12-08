"""Audit signed cohorts and independent group means without using diagnosis labels."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

q = Path(__file__).resolve().parents[1]
def read(path):
    return json.loads(path.read_bytes())

sources = defaultdict(lambda: defaultdict(list))
for filename in ('sources.private.json','extra.private.json'):
    for key, views in read(q/'tg0-lw'/filename).items():
        for atlas, files in views.items():
            sources[key][atlas].extend(map(Path,files))
for key,views in read(q.parent/'task10/index.private.json').items():
    for atlas,files in views.items():
        sources[key][atlas].extend(q.parent/'task10/series'/f for f in files)
for root in ('diseases','supplement','restored','cc200-ext'):
    folder = q/'external16'/root
    manifest = read(folder/'manifest.private.json')
    for key,views in manifest['sources'].items():
        for atlas,files in views.items():
            sources[key][atlas].extend(folder/f for f in files)
    for person in manifest.get('nyu',[]):
        sources['ADHD-200/'+person['participant_id']]['Power264'].append(folder/person['series'])
panels={}
for task in ('asd','adhd','ucla'):
    panels['dev-'+task]=read(q/'eval/C3ns-s11-half'/f'{task}.private.json')['keys']
for task in ('asd','adhd','nyu','ucla'):
    panels['ext-'+task]=read(q/'external16/scores/Pearson'/f'{task}.private.json')['keys']
def series(key,atlas):
    n={'AAL116':116,'Power264':264,'CC200':200}[atlas]
    for path in sources[key][atlas]:
        if path.exists():
            a=np.load(path,mmap_mode='r',allow_pickle=False)
            if a.ndim==2 and n in a.shape and a.shape!=(n,n):
                return a if a.shape[1]==n else a.T
def fc(a):
    c=np.corrcoef(a.T)
    return np.nan_to_num(c)
result={}
for tag,keys in panels.items():
    counts={at:sum(series(key,at) is not None for key in keys) for at in ('AAL116','Power264','CC200')}
    result[tag]=dict(n=len(keys),series=counts,any_series=sum(any(series(key,at) is not None for at in counts) for key in keys))
# The separate PCP archive includes ASD participants missing from the saved NPY banks.
pcp = {'ABIDE-I/'+str(int(p.stem.split('_')[-1])) for p in (q/'task18/roi-private/aal').glob('*.1D')
       if p.is_file() and p.stat().st_size>0}
for tag,keys in panels.items():
    result[tag]['any_series']=sum(k in pcp or any(series(k,at) is not None for at in result[tag]['series']) for k in keys)
    result[tag]['series']['AAL116']=sum(k in pcp or series(k,'AAL116') is not None for k in keys)
def comparison(ref, test):
    a=np.mean(ref,axis=0); b=np.mean(test,axis=0)
    uv=np.triu_indices(len(a),1)
    y=b[uv]
    def corr(x):
        return float(np.corrcoef(x,y)[0,1])
    real=corr(a[uv]); generator=np.random.default_rng(25); null=[]
    for _ in range(2000):
        ix=generator.permutation(len(a))
        null.append(corr(a[ix[uv[0]],ix[uv[1]]]))
    return dict(n_ref=len(ref),n_test=len(test),r=real,null_95=np.quantile(null,[.025,.975]).tolist(),p=(1+sum(v>=real for v in null))/2001)
# Public PCP ABIDE-I Pitt reference, evaluated against other sites' signed ASD records.
rois=sorted((q/'task18/roi-private/aal').glob('Pitt_*.1D'))
pitt={'ABIDE-I/'+str(int(p.stem.split('_')[-1])) for p in rois}
ref=[fc(np.loadtxt(p,comments='#')) for p in rois]
test=[fc(a) for key in panels['dev-asd'] if key not in pitt and (a:=series(key,'AAL116')) is not None]
result['AAL116']=comparison(ref,test)
# ADHD-200 PKU is part of a named pretraining cohort. UCLA is a disjoint comparison group.
adhd=read(q/'eval/C3ns-s11-half/adhd.private.json')
ref=[fc(a) for key,site in zip(adhd['keys'],adhd['site']) if site=='PKU' and (a:=series(key,'Power264')) is not None]
test=[fc(a) for key in panels['dev-ucla'] if (a:=series(key,'Power264')) is not None]
result['Power264']=comparison(ref,test)
print(json.dumps(result,allow_nan=False))
