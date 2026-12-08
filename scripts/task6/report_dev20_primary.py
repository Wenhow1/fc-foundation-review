import numpy as np,json,csv
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
from pathlib import Path
base=Path('/root/autodl-tmp/fc/runs/task6-dev20-full/primary-diagnostic')
out={}
for t in ['asd','adhd','ucla']:
 d=base/t
 if not (d/'done.json').exists():continue
 rr=list(csv.DictReader((d/'fold_metrics.csv').open()))
 assert len(rr)==10
 scores={}
 for arm in ['raw_FC','Clean_full_H1']:
  a=[r for r in rr if r['source']==arm]
  scores[arm]={k:float(np.mean([float(r[k]) for r in a])) for k in ['AUC','ACC_05','SEN_05','SPE_05','BA_05','ACC_youden','SEN_youden','SPE_youden']}
 rng=np.random.default_rng(11)
 auc=np.zeros((2001,2))
 ap=np.zeros(2);seen=set()
 for fold in range(5):
  pair=[json.loads((d/a/f'fold{fold}.private.json').read_text()) for a in ['raw_FC','Clean_full_H1']]
  a,b=pair
  assert a['people']==b['people'] and a['y']==b['y'] and not seen.intersection(a['people']);seen.update(a['people'])
  y=np.array(a['y']);zero=np.flatnonzero(y==0);one=np.flatnonzero(y==1);n,m=len(zero),len(one)
  ix=np.vstack([np.r_[zero,one],np.column_stack([rng.choice(zero,(2000,n)),rng.choice(one,(2000,m))])])
  for j,r in enumerate(pair):
   p=np.array(r['p'])
   assert abs(roc_auc_score(y,p)-r['summary']['AUC'])<1e-9
   ranks=rankdata(p[ix],axis=1);auc[:,j]+=(ranks[:,n:].sum(axis=1)-m*(m+1)/2)/(m*n)/5
   ap[j]+=average_precision_score(y,p)/5
 assert len(seen)=={'asd':757,'adhd':416,'ucla':171}[t]
 delta=auc[:,1]-auc[:,0];out[t]=dict(n=len(seen),scores=scores,AP_raw=ap[0],AP_frozen=ap[1],auc_delta=delta[0],ci95=np.quantile(delta[1:],[.025,.975]).tolist())
print(json.dumps(out,indent=2))
