"""Replay the archived 45-slot heads privately to recover training-side thresholds."""
import csv
import inspect
import json
import sys
import numpy as np
from sklearn.metrics import roc_curve
import readout45 as old
import mlp45

cuts = []
arm, task = sys.argv[1:]
out = old.b / 'seeds29/replay' / arm
out.mkdir(parents=True, exist_ok=True)
reference = json.loads((old.b / 'slots45' / arm / (task + '.json')).read_text())


def traced_curve(y, p):
    fpr, tpr, thresholds = roc_curve(y, p)
    cuts.append(float(thresholds[np.argmax(tpr - fpr)]))
    return fpr, tpr, thresholds


def compare(parts, records, expected):
    _, _, _, protocol, method = parts
    path = old.b.joinpath('private/probabilities', *parts[:-1], method + '.csv')
    with path.open() as stream:
        saved = {r['person']: r for r in csv.DictReader(stream)}
    assert len(saved) == len(records)
    for key, fold, label, prob in records:
        row = saved[key]
        assert (fold, label, prob) == (row['fold'], int(row['y']), float(row['prob']))
    assert expected == reference[method][protocol]['AUROC']
    assert len(cuts) == (5 if protocol == 'fivefold' else 1)
    (out / f'{task}-{method}-{protocol}-cuts.json').write_text(json.dumps(cuts))
    cuts.clear()


old.roc_curve = mlp45.roc_curve = traced_curve
old.save = compare
# Isolate scratch arrays and replay outputs from the archived experiment.
source = inspect.getsource(old.run)
assert source.count("out=b/'slots45'/arm") == 1
if (out / f'{task}-mean-fivefold-cuts.json').exists() and not (out / (task+'.json')).exists():
    # The first captured threshold proves all three scratch matrices were filled.
    assert all((out / f'{task}-{name}.scratch.npy').is_file() for name in ('mean','slots','flat'))
    source = source.replace('arr={}', "arr={name:np.load(out/f'{task}-{name}.scratch.npy',mmap_mode='r') for name in methods}")
    source = source.replace('enumerate(rows)', 'enumerate([])')
exec(compile(source.replace("out=b/'slots45'/arm", "out=b/'seeds29/replay'/arm"),
             '<private-readout-replay>', 'exec'), old.__dict__)
old.run(arm, [task])
