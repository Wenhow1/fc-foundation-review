"""Verify the two mixed sites on the held-out development participants."""
import csv,json,statistics,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,log_loss
root=Path(sys.argv[1])
sites=json.loads((root/'task7-stable/sites.private.json').read_text())
writer=csv.writer(sys.stdout)
writer.writerow(['model','metric','fold_mean','fold_sd'])
for name,folder in [('raw Power264',root/'task6-dev20-full/task7-E2-raw/adhd'),('full',root/'task6-dev20-full/task7-E2/adhd'),('base1e-4-2L',root/'task6-dev20-base1e-4-2L/task7-E2/adhd')]:
    metrics={};seen=set()
    for fold in range(5):
        r=json.loads((folder/f'fold{fold}.private.json').read_text())
        assert not seen.intersection(r['ids'])
        seen.update(r['ids'])
        s=np.asarray([sites[k] for k in r['ids']]);p=np.asarray(r['prob']);y=np.asarray(r['y'])
        assert set(s)=={'PKU','KKI'}
        wins=total=0
        for site in set(s):
            a=p[(s==site)&(y==1)];b=p[(s==site)&(y==0)]
            wins+=np.sum(a[:,None]>b)+.5*np.sum(a[:,None]==b);total+=len(a)*len(b)
        m={'within_site_AUC':wins/total,'pooled_fold_AUC':roc_auc_score(y,p),'loss':log_loss(y,p)}
        assert abs(m['within_site_AUC']-r['summary']['within_site_AUC'])<1e-10
        for label,t in [('05',.5),('youden',r['cut'])]:
            pred=p>=t
            sen=pred[y==1].mean();spe=(~pred[y==0]).mean()
            for k,v in [('BA',(sen+spe)/2),('SEN',sen),('SPE',spe),('ACC',(pred==y).mean())]:m[k+'_'+label]=v
        for k,v in m.items():metrics.setdefault(k,[]).append(v)
    assert len(seen)==277
    for k,vs in metrics.items():writer.writerow([name,k,statistics.mean(vs),statistics.stdev(vs)])
