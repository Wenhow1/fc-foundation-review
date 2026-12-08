"""Aggregate the three matched seed trajectories, resampling people jointly."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_abide_raw_pair import read,sha
from classify_abide_people5 import paired_interval

def summarize(run):
    rows=read(run.parent/'abide_fusion_people5_20261111/folds.private.json')
    rows=[r for r in rows if len(r['views'])==5]
    y=np.array([r['y'] for r in rows])
    folds=np.array([r['fold'] for r in rows])
    protocol=read(run.parent/'abide_raw_glasser_power_436_20261112/protocol.json')
    p0,p10,stats=[],[],[]
    for seed in (11,23,37):
        artifact=run/f'seed{seed}.json'
        assert sha(artifact)==read(run/f'seed{seed}.verified.json')['sha256']
        with np.load(run/f'seed{seed}.private.npz') as oof:
            p0.append(oof['0'])
            p10.append(oof['10'])
        stats.append(read(artifact)['delta'])
    assert len(y)==436
    return {'seeds':[11,23,37],'mean_AUROC_gain':float(np.mean(stats)),
            'paired_subject_interval':paired_interval(y,folds,np.stack(p10),np.stack(p0),protocol),
            'positive_seeds':int(np.sum(np.array(stats)>0)), 'n':len(y)}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    print(json.dumps(summarize(args.run.resolve()),indent=2))
