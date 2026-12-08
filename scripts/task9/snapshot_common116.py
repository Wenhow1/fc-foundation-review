"""Aggregate existing public receipts and their paired resamples, without emitting individuals."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent/'common116'
GROUPS = {
    'C3-half': tuple(f'C3-s{i}-half' for i in (11,12,13)),
    'C3ns-half': tuple(f'C3ns-s{i}-half' for i in (11,12,13,14)),
}
TASKS = ('asd','adhd','ucla')
ENDPOINTS = tuple(('dev',t) for t in TASKS) + tuple(('external',t) for t in ('asd','adhd','nyu','ucla'))
METHODS = ('b','R')

def ci95(draws):
    return np.quantile(draws,(.025,.975),axis=0).T.tolist()


def snapshot(cutoff):
    def accepted(p):
        return p.is_file() and p.stat().st_mtime<=cutoff

    runs={}
    status={}
    collected={}
    populations={}
    for group,tags in GROUPS.items():
        for tag in tags:
            root=OUT/tag
            state=root/'status.json'
            if accepted(state):
                status[tag]=json.loads(state.read_bytes())
            for phase,task in ENDPOINTS:
                name=f'{phase}-{task}'
                p=root/f'{name}.json'
                if not accepted(p):
                    continue
                receipt=json.loads(p.read_bytes())
                runs.setdefault(tag,{})[name]=receipt
                populations[name]=receipt['coverage']
                with np.load(root/f'{name}-bootstrap.private.npz',allow_pickle=False) as store:
                    for version,methods in receipt['output'].items():
                        for k,value in methods.items():
                            key=(group,name,version,k)
                            group_data=collected.setdefault(key,[])
                            dd = store[f'{version}_{k}']
                            bd = store[f'balanced_metrics_{k}'] if version=='balanced' else None
                            group_data.append((value,dd,bd))
    means={}
    for (group,name,version,k),rows in collected.items():
        values,draws,balanced=zip(*rows)
        m=np.array([v['metrics'] for v in values])
        out=dict(k=len(rows),registered=len(GROUPS[group]),mean=m.mean(0).tolist(),
                 sd=m.std(0,ddof=1).tolist() if len(rows)>1 else None,
                 native_mean=np.mean([v['ref'] for v in values],axis=0).tolist(),
                 delta=np.mean([v['delta'] for v in values],axis=0).tolist(),
                 ci95=ci95(np.mean(draws,axis=0)))
        if version=='balanced':
            out['n']=values[0]['n']
            out['metric_ci95']=ci95(np.mean(balanced,axis=0))
        means.setdefault(group,{}).setdefault(name,{}).setdefault(version,{})[k]=out
    return dict(status=status,runs=runs,means=means,populations=populations)
