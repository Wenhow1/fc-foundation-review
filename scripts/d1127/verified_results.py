"""Emit only complete aggregate D endpoints or complete E2 four-task readouts."""
import json,math,sys
from pathlib import Path
b=Path('/root/autodl-tmp/fc/runs/arch25')
tasks=('adhd','sz_cobre','sz_ucla','sz_pooled')
def read(p):return json.loads(p.read_text())
def scores(row):
    out={k:row[k] for k in ('AUROC','ACC','BA','sensitivity','specificity')}
    assert all(0<=x<=1 for x in out.values())
    return out
def result(arm):
    if arm in ('E2-45','D1024-2L-45'):
        runs=b/'slots45'/arm[:-3]
        paths=[runs/(t+'.json') for t in tasks]
        if not all(p.exists() for p in paths):return
        data={}
        for t,p in zip(tasks,paths):
            methods=read(p); assert set(methods)=={'mean','slots','flat','slots-MLP-0.2','slots-MLP-0.5','flat-MLP-0.2','flat-MLP-0.5'}
            data[t]={}
            for m,prot in methods.items():
                row=prot['fivefold']
                assert len(row['losses'])==5 and sorted(f['fold'] for f in row['losses'])==list(range(5))
                assert sum(f['n_test'] for f in row['losses'])==row['n']
                data[t][m]=dict(**scores(row),n=row['n'],fold_aggregate_losses=row['losses'])
        return data
    d=b/arm
    if not (b/'reports'/('allmetrics-'+arm+'.json')).exists():return
    assert read(d/'train/done.json')==dict(epoch=20,updates=82260)
    h=read(d/'train/epochs.json')['history'];assert [x['epoch'] for x in h]==list(range(1,21))
    metrics=read(b/'reports'/('allmetrics-'+arm+'.json'))
    assert all(t+'-fivefold' in metrics for t in (*tasks,'asd')) and 'asd-original' in metrics
    return dict(parameters=read(d/'checks.json')['parameters'],branches=read(d/'checks.json')['branches'],resources=read(d/'measured_run.json'),
                epoch=[dict(epoch=x['epoch'],REST1=x['hcp']['E'][0],REST2=x['hcp']['E'][1],validation217=x['v21']['all']['E'],seconds=x['seconds']) for x in h],
                downstream={key:scores(row) for key,row in metrics.items()})
if __name__=='__main__':
    print(json.dumps({a:r for a in sys.argv[1:] if (r:=result(a)) is not None},allow_nan=False))
