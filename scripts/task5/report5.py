import csv,json,time
from pathlib import Path
from statistics import mean,stdev
import numpy as np
from sklearn.metrics import roc_auc_score
b=Path('/root/autodl-tmp/fc/runs/arch25');d=b/'task5'
tasks=['asd','adhd','sz_cobre','sz_ucla','sz_pooled']
def export(name,rows):
    p=d/(name+'.csv')
    with p.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def summarize(arm):
    r=json.loads((b/'reports'/(arm+'.json')).read_text())
    hist=json.loads((b/arm/'train/epochs.json').read_text())['history']
    assert len(hist)==20 and r['asd']['site']['n']==160
    folds=[]
    for t in tasks:
        y=np.array([r0['y'] for r0 in json.loads((b.parents[1]/'runs/task30/private'/(t+'.json')).read_text())])
        for i in range(5):
            with np.load(b/'private'/arm/t/f'fold{i}.npz') as z:folds.append(roc_auc_score(y[z['te']],z['test']))
    return dict(arm=arm,five_task_foldmean=mean(folds),five_task_pooled=mean(r[t]['AUROC'] for t in tasks),ASD_site=r['asd']['site']['AUROC'],REST2=hist[-1]['hcp']['E'][1])
def gpu():
    for name,bases in [('masking',['M3','D512-2L','Mask75']),('knowledge',['E2','KFull','KSelect','KRandom'])]:
        out=[]
        for seed in [11,12,13]:
            group=[base+(f'-seed{seed}' if seed!=11 or base=='Mask75' else '') for base in bases]
            while not all((b/'reports'/('allmetrics-'+a+'.json')).exists() for a in group):time.sleep(30)
            out+=[summarize(a) for a in group]
        export(name,out)
def cpu():
    ref=list(csv.DictReader((b/'tonight01/schaefer/three_targets.csv').open()))
    out=[]
    for r in ref:
        if 'per-atlas' in r['Mode']:continue
        out.append(dict(task=r['Task'],protocol=r['Evaluation'],target=r['Readout'],components='full',mode=r['Mode'],n=r['N'],auc=r['Test AUC ↑']))
    while not (d/'a0/passed.json').is_file():time.sleep(30)
    extra=list(json.loads((d/'a0/passed.json').read_text())['selected'])
    for t in tasks:
        for target in ['128','228','45','AAL116','Sch116']+extra:
            root=d/'private'/t/target
            expect=(4 if t in ('asd','sz_pooled') else 2)*(6 if t=='asd' else 5)
            while len(list(root.glob('*/*/fold*.json')))<expect:time.sleep(30)
            for folder in sorted(root.glob('*/*')):
                rr=[json.loads(p.read_text()) for p in sorted(folder.glob('fold*.json'))]
                keys=[k for row in rr for k in row['people']]
                assert len(set(keys))==len(keys) and len(rr)==(1 if folder.name=='UM1-YALE' else 5)
                for k in rr[0]['scores']:
                    auc=[]
                    for row in rr:
                        z=row['scores'][k];v=roc_auc_score(row['y'],z['prob'])
                        np.testing.assert_allclose(v,z['AUC'],atol=1e-12,rtol=0);auc.append(v)
                    out.append(dict(task=t,protocol=folder.name,target={'AAL116':'116','Sch116':'Schaefer100+TianS1'}.get(target,target),
                        components='full' if k=='1024' else k,mode=folder.parent.name,n=len(keys),auc=f'{mean(auc):.8f}'+(f' ± {stdev(auc):.8f}' if len(auc)>1 else '')))
    export('readouts',[r for r in out if not r['mode'].startswith('leave-')])
    export('loao',[r for r in out if r['mode'].startswith('leave-')])
if __name__=='__main__':
    import sys
    (cpu if sys.argv[1]=='cpu' else gpu)()
