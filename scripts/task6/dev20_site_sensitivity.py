"""Exploratory H1 refit for comparison on identical mixed-site ADHD development folds."""
import csv
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import dev20_h1 as h

JOB = Path('/root/autodl-tmp/fc/runs/task6-dev20-full')


def main():
    os.umask(0o077)
    manifest, people = h.roster(JOB, 'adhd', False)
    site = {r['key']:r['site'] for r in h.read(JOB.parent/'task30/private/adhd.json')}
    subset = [r for r in people if site[r['key']] in ('PKU','KKI')]
    assert len(subset)==277 and sum(r['y'] for r in subset)==100
    out = JOB/'mixed-site-sensitivity'
    if not (out/'done.json').exists():
        with threadpool_limits(limits=2):
            h.run(JOB,'adhd',False,out,manifest,subset,2)
    eligible = {r['key']:r for r in subset}
    answer = {}
    for label,path in [('full_training_roster',JOB/'results/adhd'),('mixed_site_training_roster',out)]:
        with (path/'private/predictions.csv').open() as fp:
            rows = [r for r in csv.DictReader(fp) if r['source']=='outer_test' and r['fusion']=='R' and r['person'] in eligible]
        assert len(rows)==len({r['person'] for r in rows})==277
        assert all(int(r['fold'])==eligible[r['person']]['fold'] and int(r['y'])==eligible[r['person']]['y'] for r in rows)
        stats = []
        for fold in range(5):
            part = [r for r in rows if int(r['fold'])==fold]
            y = np.array([int(r['y']) for r in part])
            p = np.array([float(r['probability']) for r in part])
            s = np.array([site[r['person']] for r in part])
            aucs, pairs = [], []
            for group in ('PKU','KKI'):
                ix = s==group
                count = int(y[ix].sum())*int((1-y[ix]).sum())
                if count:
                    aucs.append(roc_auc_score(y[ix],p[ix])); pairs.append(count)
            scored=h.metrics(y,p,.5)
            stats.append(dict(auc=scored['AUC'],acc=scored['ACC_05'],sen=scored['SEN_05'],spe=scored['SPE_05'],
                              within_site_auc=float(np.average(aucs,weights=pairs))))
        answer[label]={k:float(np.mean([r[k] for r in stats])) for k in stats[0]}
    h.write(out/'paired_cohort_summary.json',answer)


if __name__=='__main__':
    main()
