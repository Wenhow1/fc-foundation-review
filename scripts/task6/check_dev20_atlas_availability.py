"""Quantify whether available atlas sets can predict labels on the frozen development folds."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path('/root/autodl-tmp/fc/runs')
FULL = ROOT/'task6-dev20-full'
sets = json.loads((FULL/'manifest.json').read_text())['tasks']
out = {}
for task, rows in sets.items():
    groups = np.array(['+'.join(sorted(r['atlases'])) for r in rows])
    folds = np.array([r['fold'] for r in rows])
    y = np.array([r['y'] for r in rows])
    variants = {}
    for variant, directory in [('clean', FULL), ('clean_abcd', ROOT/'task6-dev20-abcd-full')]:
        with (directory/'results'/task/'private/predictions.csv').open() as f:
            saved = [r for r in csv.DictReader(f) if r['source']=='outer_test' and r['fusion']=='R']
        pred = {r['person']:r for r in saved}
        assert len(pred)==len(saved)==len(rows)
        for r in rows:
            assert int(pred[r['key']]['fold'])==r['fold'] and int(pred[r['key']]['y'])==r['y']
        prob = np.array([float(pred[r['key']]['probability']) for r in rows])
        same, availability, per_group = [], [], {k:[] for k in sorted(set(groups))}
        for fold in range(5):
            tr,te = folds!=fold,folds==fold
            train_rates = {k:(y[tr&(groups==k)].sum()+1)/(sum(tr&(groups==k))+2) for k in per_group}
            availability.append(roc_auc_score(y[te],[train_rates[k] for k in groups[te]]))
            weighted = []
            for k, metrics in per_group.items():
                use = te&(groups==k)
                cases=int(y[use].sum())
                pairs=cases*(int(use.sum())-cases)
                if pairs:
                    auc=roc_auc_score(y[use],prob[use])
                    weighted.append((auc,pairs))
                    metrics.append(float(auc))
            same.append(np.average([a for a,_ in weighted],weights=[w for _,w in weighted]))
        variants[variant] = dict(availability_only_auc=float(np.mean(availability)),
                                 same_availability_pair_auc=float(np.mean(same)),
                                 group_aucs={k:float(np.mean(v)) if len(v)==5 else None for k,v in per_group.items()})
    out[task]=dict(groups={k:dict(n=int(sum(groups==k)),patients=int(y[groups==k].sum())) for k in sorted(set(groups))},
                   comparisons=variants)
print(json.dumps(out,indent=2,allow_nan=False))
