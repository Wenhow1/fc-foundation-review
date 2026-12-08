import csv,json,time
from pathlib import Path
from statistics import mean,stdev
b=Path('/root/autodl-tmp/fc/runs/arch25')
root=b/'tonight01/schaefer'
old=b/'slots116/public/slots116.csv'
while len(list((root/'private').glob('*/*/*/*/fold*.json')))<74:time.sleep(30)
with old.open() as f:rows=list(csv.DictReader(f))
fields=list(rows[0])
for source in rows.copy():
    if source['Readout']!='116':continue
    row=source.copy();row['Readout']='Schaefer100+TianS1'
    task=row['Task'];proto=row['Evaluation'];mode=row['Mode']
    by=mode=='all / per-atlas'
    rr=[json.loads(p.read_text()) for p in sorted((root/'private'/task/row['Readout']/('all' if by else mode)/proto).glob('fold*.json'))]
    assert len(rr)==(5 if proto=='fivefold' else 1)
    assert len(set(k for r in rr for k in r['person']))==int(row['N'])
    def fmt(v):
        return f'{mean(v):.8f} ± {stdev(v):.8f}' if len(v)>1 else f'{v[0]:.8f}'
    if by:row['Test AUC ↑']=fmt([r['per_atlas'][row['Test atlases']] for r in rr])
    else:
        for col,k in zip(fields[8:14],('AUC','ACC','SEN','SPE','train_AUC','gap')):
            row[col]=fmt([r[k] for r in rr])
        row[fields[-1]]=', '.join(f"{r['C']:g} ({r['position']})" for r in rr)
    rows.append(row)
with (root/'three_targets.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
