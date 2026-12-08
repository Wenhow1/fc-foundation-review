"""Internal diagnostic only. Refresh after each newly completed supervised fold."""
from pathlib import Path
import json,time,csv
import numpy as np
from sklearn.metrics import roc_auc_score
base=Path('/root/autodl-tmp/fc/runs/task3_baselines30/private')
out=Path('/root/autodl-tmp/fc/runs/arch25/task5')
last=-1
while True:
    paths=[p for m in ('braingnn','brainnetcnn','bnt') for p in base.glob('*/'+m+'/*.json')]
    if len(paths)!=last:
        rows=[]
        for p in paths:
            r=json.loads(p.read_text())
            with np.load(p.with_suffix('.npz')) as z:
                pred=z['p'];y=z['y'];h=pred>=r['threshold'];auc=roc_auc_score(y,pred)
                np.testing.assert_allclose(auc,r['test']['auc'],rtol=0,atol=1e-12)
                rows.append(dict(task=p.parent.parent.name,model=p.parent.name,fold=p.stem,epoch=r['epoch'],n=len(y),
                  prob_sd=float(pred.std()),distinct=len(np.unique(pred)),pred_pos=float(h.mean()),auc=auc,
                  threshold=r['threshold'],single_class=int(np.unique(h).size==1)))
        tmp=out/'deep_internal.tmp'
        with tmp.open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        tmp.replace(out/'deep_internal.csv');last=len(paths)
    if len(paths)==78:break
    time.sleep(60)
