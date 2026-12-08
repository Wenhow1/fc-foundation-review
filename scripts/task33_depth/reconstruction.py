"""Aggregate the completed depth run with the original task 33 paired resamples."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

FC=Path('/root/autodl-tmp/fc')
sys.path.insert(0,str(FC/'ops/task33'))
from report import estimates
BASE=FC/'runs/task33_depth'
OUT=BASE/'reports'
RUN=FC/'runs/task33/deep_11'
MET=('REST1','REST2','v2.1_217')


def write(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    ck=torch.load(RUN/'epoch_020.pt',weights_only=False,map_location='cpu')
    cfg=ck['config']
    assert (cfg['layers'],cfg['width'],cfg['heads'],cfg['qk_norm'],cfg['cosine'],cfg['variant'],cfg['seed'])==(6,512,8,True,True,'V4',11)
    h=json.loads((RUN/'epochs.json').read_text())['history']
    assert ck['step']==82260 and [r['epoch'] for r in h]==list(range(1,21)) and len(ck['history'])==20
    params=json.loads((RUN/'short_test.json').read_text())['parameters']
    data=estimates()
    with np.load(BASE/'private/reference_draws.npz',allow_pickle=False) as ref:
        data.update({k:ref[k] for k in ref.files})
    rows=[]; prior=None; worst=0
    for i,r in enumerate(h,1):
        a,b=r['hcp']['E']; v=r['v21']['all']['E']
        drop=0 if prior is None else max(0,prior-b)
        worst=max(worst,drop); prior=b
        rows.append(dict(run='deep_11',epoch=i,REST1=a,REST2=b,**{'v2.1_217':v},alerts=len(r['alerts']),drop_pp=drop,max_drop_to_date_pp=worst))
    write('epochs.tsv',rows)
    pairs=[]
    for ep in (10,15,20):
        deep=data[f'deep_11/{ep}']; base=data[f'V4_11/{ep}']
        assert deep.shape==base.shape==(3,10001)
        np.testing.assert_allclose(deep[:,0],[rows[ep-1][m] for m in MET],atol=1e-8,rtol=0)
        for m,d,b in zip(MET,deep,base):
            diff=d-b; lo,hi=np.quantile(diff[1:],[.025,.975])
            pairs.append(dict(epoch=ep,metric=m,deep=d[0],base=b[0],delta=diff[0],low=lo,high=hi))
    write('paired.tsv',pairs)
    r=next(x for x in pairs if x['epoch']==20 and x['metric']=='REST2')
    ok=bool(r['deep']>30.705 and r['low']>0)
    rec=dict(parameters=params,steps=ck['step'],max_drop_pp=worst,total_monitor_alerts=sum(x['alerts'] for x in rows),
             anomalous=bool(worst>5 or rows[-1]['REST2']<21.76),qualifies=ok)
    (OUT/'decision.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(rec,flush=True)


if __name__=='__main__':main()
