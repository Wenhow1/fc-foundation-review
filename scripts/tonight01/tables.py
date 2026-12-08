"""Generate aggregate training comparisons once their final frozen readouts exist."""
import csv,json,os,time
from pathlib import Path
from statistics import mean

b=Path('/root/autodl-tmp/fc/runs/arch25')
tasks=['asd','adhd','sz_cobre','sz_ucla','sz_pooled']
def record(arm):
    if not (b/'reports'/('allmetrics-'+arm+'.json')).is_file():return None
    r=json.loads((b/'reports'/(arm+'.json')).read_text())
    h=json.loads((b/arm/'train/epochs.json').read_text())['history']
    assert len(h)==20 and r['asd']['site']['n']==160
    return dict(arm=arm,five_task=mean(r[t]['AUROC'] for t in tasks),ASD_site=r['asd']['site']['AUROC'],REST2=h[-1]['hcp']['E'][1])
def export(name,rows):
    p=b/'tonight01'/(name+'.csv')
    with p.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
groups={'knowledge':['E2','E2-seed12','E2-seed13','KFull','KSelect','KRandom'],
        'masking':['M3','D512-2L','M3-seed12','D512-2L-seed12','M3-seed13','D512-2L-seed13'],
        'sparse':['D512-2L','D512-E21']}
while groups:
    for name,arms in list(groups.items()):
        rows=[record(a) for a in arms]
        if any(r is None for r in rows):continue
        if name=='masking':
            for i in range(0,6,2):
                a,c=rows[i:i+2]
                rows.append({k:(a[k]+' minus '+c[k] if k=='arm' else a[k]-c[k]) for k in a})
        export(name,rows);del groups[name]
    if groups:time.sleep(60)
