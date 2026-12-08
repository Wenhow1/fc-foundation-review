"""Aggregate matched H2 minus H1 draws over seeds using the same participants."""
import sys
import time
from pathlib import Path
Q = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Q))
from common116 import paired_draws, task_metrics, np
from external16.protocol import read, write

for task in ('asd','adhd','ucla'):
    seeds, replicates = {}, []
    for seed in (11,12,13,14):
        tag = f'C3ns-s{seed}-half'
        root = Q/'head1207-common116' if seed==11 else Q/'task25/heads'/tag
        path = root/'private'/task/'H2.private.json'
        while not path.exists():
            time.sleep(45)
        h2 = read(path)
        base = read(Q/'common116'/tag/f'dev-{task}.private.json')
        assert h2['checkpoint']==base['checkpoint'] and h2['site']==base['sites']
        assert all(h2[k]==base[k] for k in ('keys','fold','y'))
        h1 = dict(h2,p=base['p']['b'])
        draws = paired_draws(h2,h1)
        replicates.append(draws)
        seeds[seed] = dict(H1=task_metrics(h1,h1['p']).tolist(),H2=task_metrics(h2,h2['p']).tolist(),
                           paired_ci=np.quantile(draws,[.025,.975],axis=0).T.tolist())
    write(Q/'task25'/f'heads-{task}-paired.json',dict(seeds=seeds,
          ci_mean_difference=np.quantile(np.mean(replicates,axis=0),[.025,.975],axis=0).T.tolist()))
