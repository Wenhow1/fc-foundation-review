"""After E20, compare the same N1 predictions to both registered controls."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from scipy.stats import rankdata

D=Path(__file__).resolve().parent;E=D.parent/'task9/eval'
def read(tag,name):return json.loads((E/tag/(name+'.json')).read_bytes())
denfile=D.parents[1]/'data/gps_baseline_v1_gpu_20261117/hcp_errors.private.npy'
assert hashlib.sha256(denfile.read_bytes()).hexdigest()=='2d44cd70d207ca20c5760e32658764b5dcb4e88255056461266c7219d39ded78'
den=np.load(denfile)[:,:,0,1].mean(1);assert den.shape==(72,)
# Use the unchanged task 9 paired five-fold / ADHD within-site estimand.
text=(D.parent/'task9/evaluate.py').read_text()
exec('def boot('+text.split('def boot(',1)[1].split('with torch.inference_mode():',1)[0])
tag=sys.argv[1] if len(sys.argv)>1 else 'N1'
sys.path.insert(0,str(D.parent/'task9'))
from weekend11 import JOBS,BACKFILL,TG1_TASK15,ID17,ABCD19
from mask20 import ARMS as MASK20, BASELINE as MASK20_BASELINE
from stability14 import CONTROLS as STABILITY_CONTROLS
from seed12 import REFERENCES as REPLICATION_REFERENCES
from task21 import ABLATIONS, BASELINE as TASK21_BASELINE
assert tag in ('N1','TV-B',*JOBS,*BACKFILL)
out={}
references=('B11','C2')
if tag in TG1_TASK15:
    group='C3ns' if tag.endswith('C3ns') else 'C3'
    seeds=(11,12,13,14) if group=='C3ns' else (11,12,13)
    references=tuple(f'{group}-s{s}-half' for s in seeds)
if tag=='ID1a':
    references+=('C2-s12','C2-s13')
elif tag=='ID1a-1L':
    references+=('C3ns-s11',)
elif tag.startswith('ID1b') or tag=='ID1-hard':
    references+=('ID1a',)
if tag in STABILITY_CONTROLS:
    references+=(STABILITY_CONTROLS[tag],)
    if tag in ('C3ns-s12-half','C2-s13-half'):
        references+=(tag.removesuffix('-half'),)
fill_controls={'K1-s12-half':'K1-s12','P0-C-s12-half':'P0-C','C3-s11-half':'C3'}
fill_controls.update({'C3-s12-half':'C3-s12','C3-s13-half':'C3-s13'})
if tag in fill_controls:
    references+=(fill_controls[tag],)
if tag in ABCD19:
    references+=('C3ns-s11-half',)
if tag in MASK20:
    references=(MASK20_BASELINE,)
if tag in ID17:
    references+=tuple(ref for ref in ID17[tag][2] if (E/ref/'complete.json').is_file())
if tag in REPLICATION_REFERENCES:
    references=(REPLICATION_REFERENCES[tag],)
if tag in ABLATIONS:
    references=(TASK21_BASELINE,)
for ref in dict.fromkeys(references):
    a=read(tag,'mse.private');b=read(ref,'mse.private');assert a['keys']==b['keys']
    rng=np.random.default_rng(11);ix=rng.integers(0,72,(2000,72))
    dif=np.array(b['rest'])-np.array(a['rest'])
    paired=100*dif[ix].mean(1)/den[ix].mean(1)
    result=dict(validation_mse_difference=np.mean(a['mse'])-np.mean(b['mse']),rest_n=72,rest_difference_pp=[100*dif.mean()/den.mean(),*np.quantile(paired,[.025,.975])])
    ms=np.array(a['mse'])-np.array(b['mse']);mi=rng.integers(0,len(ms),(2000,len(ms)))
    result['validation_mse_ci95']=np.quantile(ms[mi].mean(1),[.025,.975]).tolist()
    for task in ('asd','ucla','adhd'):
        x=read(tag,task+'.private');y=read(ref,task+'.private')
        assert all(x[k]==y[k] for k in ('keys','fold','site','y'))
        result[task]=boot(*[np.array(x[k]) for k in ('y','fold','site')],[np.array(x['p']),np.array(y['p'])])
    out[ref]=result
if tag=='TV-B':
    value=read(tag,'reconstruction')['rest']
    controls=[read(r,'reconstruction')['rest'] for r in ('B11','C2')]
    out['REST2']=dict(value=value,controls=controls,interpretation='达到或超过 C2' if value>controls[0] and value>=controls[1] else '介于 B11 与 C2' if value>controls[0] else '不高于 B11')
p=(D.parent/'task10' if tag=='TV-B' else D)/(tag+'-E20-controls.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(p)
