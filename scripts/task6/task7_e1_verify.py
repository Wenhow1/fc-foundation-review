"""Export only development fold aggregates after checking the stored probabilities."""
import csv,json,statistics
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import roc_auc_score,log_loss
root=Path(sys.argv[1])
writer=csv.writer(sys.stdout)
writer.writerow(['model','task','metric','fold_mean','fold_sd'])
for model in ('full','base1e-4-2L'):
    for task,n in [('asd',757),('adhd',416),('ucla',171)]:
        dest=root/('task6-dev20-'+model)/'task7-E1'/task
        seen=set(); values={}
        for fold in range(5):
            r=json.loads((dest/f'fold{fold}.private.json').read_text())
            assert not seen.intersection(r['ids'])
            seen.update(r['ids'])
            y=np.array(r['y']);p=np.array(r['prob'])
            metrics=dict(AUC=roc_auc_score(y,p),loss=log_loss(y,p))
            for tag,t in [('05',.5),('youden',r['cut'])]:
                pred=p>=t
                sen=pred[y==1].mean();spe=(~pred[y==0]).mean()
                for key,v in [('ACC',(pred==y).mean()),('SEN',sen),('SPE',spe),('BA',(sen+spe)/2)]:
                    metrics[key+'_'+tag]=v
            for key,v in metrics.items():
                assert abs(v-r['summary'][key])<1e-8
                values.setdefault(key,[]).append(v)
        assert len(seen)==n
        for key,vs in values.items():writer.writerow([model,task,key,statistics.mean(vs),statistics.stdev(vs)])
