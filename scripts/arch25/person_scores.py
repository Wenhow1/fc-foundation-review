"""Write person-level predictions only in the server-private run directory."""
import csv
import json
from pathlib import Path
import tempfile
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT=Path('/root/autodl-tmp/fc/runs/arch25/private/probabilities')
AUDIT=ROOT.parent.parent/'reports/probability_audit'

def save(parts, records, expected):
    people=[x[0] for x in records]
    if len(set(people))!=len(people):
        raise ValueError('Duplicate participant')
    auc=float(roc_auc_score([r[2] for r in records],[r[3] for r in records]))
    ok=auc==float(expected)
    def dest(base,ext):
        p=base.joinpath(*parts).with_name(parts[-1]+ext)
        p.parent.mkdir(parents=True,exist_ok=True)
        return p
    path=dest(ROOT,'.csv')
    if ok:
        with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False,newline='') as f:
            writer=csv.writer(f);writer.writerow(('person','fold','y','prob'));writer.writerows(records)
        Path(f.name).replace(path)
    audit=dest(AUDIT,'.json')
    tmp=audit.with_suffix('.new')
    tmp.write_text(json.dumps(dict(expected=float(expected),actual=auc,match=ok,n=len(people))))
    tmp.replace(audit)
    return ok

def collect(rows, fold, indices, probs):
    return [(rows[i]['key'],str(fold),int(rows[i]['y']),float(p)) for i,p in zip(indices,probs,strict=True)]
