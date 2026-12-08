"""Check ledger order and xyz/100 versus one allowed training cache in each of the 26 cells."""
from pathlib import Path
import csv
import json
import os
import numpy as np
from runtime23 import worker,DATA,INDEX
from data import ATLAS
def path(cell):
    ds,a=cell.split('/')
    root=Path(os.environ['FC_MV_LEDGER'])
    if ds.startswith('HCP-'):name=('A01_' if ds=='HCP-YA' else 'A02_')+a
    elif ds=='ABIDE-I':name='ABIDE_'+a
    elif ds=='OWN-A24':name=a
    elif ds=='MS-A12':name=a+'_ruleB'
    elif a=='iPA391':name='A07_'+a
    elif a.startswith('Shen'):name='A09_'+a
    else:name='ADHD_'+a
    return root/(name+'.tsv')
def main():
    seen=set();done={}
    for r in worker.read(DATA/'index.private.json'):
        if r['split']!='train':continue
        ds=r['dataset']
        if not any(ds+'/'+a not in done for a in r['atlases']+([ATLAS] if 'additional' in r else [])):continue
        for a,fc,xyz in worker.views(r,DATA,seen):
            cell=ds+'/'+a
            if cell in done:continue
            p=path(cell);rows=list(csv.DictReader(p.open(),delimiter='\t'))
            assert [int(row['fc_row']) for row in rows]==list(range(1,len(xyz)+1))
            expected=np.array([[float(row[k+'_mm']) for k in 'xyz'] for row in rows])
            error=float(np.abs(expected-100*xyz.numpy()).max())
            done[cell]=dict(rows=len(rows),coordinate_table=p.name,max_component_difference_mm=error,ordered_xyz_agree=error<=.0051)
    assert set(done)==set(INDEX)
    worker.atomic_json(Path(os.environ['FC_MV_CHECK'])/'rows.json',done)
if __name__=='__main__':main()
