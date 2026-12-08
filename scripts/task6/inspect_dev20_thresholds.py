import json,csv,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score
root=Path('/root/autodl-tmp/fc/runs/task6-dev20-full')
def cells(y,s,c):
 h=s>=c
 return np.array([np.sum(h&(y==1)),np.sum(~h&(y==1)),np.sum(h&(y==0)),np.sum(~h&(y==0))])
def choose(y,p,rule):
 fp,tp,t=roc_curve(y,p,drop_intermediate=False)
 i=np.argmax(tp-fp if rule=='J' else (tp*y.sum()+(1-fp)*(len(y)-y.sum()))/len(y))
 return t[i] if i else np.nextafter(p.max(),np.inf)
def get(rows,src):
 v=[r for r in rows if r['source']==src];return np.array([int(r['y']) for r in v]),np.array([float(r['probability']) for r in v]),{r['person'] for r in v}
out=[]
for task in ['asd','adhd','ucla']:
 d=root/'results'/task
 records=list(csv.DictReader((d/'private/predictions.csv').open()))
 published=list(csv.DictReader((d/'fold_metrics.csv').open()))
 for mode in ('R','P'):
  seen=set()
  for fold in range(5):
   rs=[r for r in records if r['fusion']==mode and int(r['fold'])==fold]
   y,p,te=get(rs,'outer_test');yi,pi,tr=get(rs,'inner_validation_OOF');ys,ps,train=get(rs,'outer_train_in_sample')
   assert len(te)==len(y) and len(tr)==len(yi) and tr==train and not (seen&te or tr&te);seen|=te
   ref=next(r for r in published if r['fusion']==mode and int(r['fold'])==fold)
   for rule,c in (('fixed',.5),('J',choose(yi,pi,'J')),('innerACC',choose(yi,pi,'ACC'))):
    if rule=='J':assert np.isclose(c,float(ref['train_youden']),rtol=0,atol=1e-14)
    tp,fn,fp,tn=map(int,cells(y,p,c));acc=(tp+tn)/len(y);sen=tp/(tp+fn);spe=tn/(tn+fp)
    if rule!='innerACC':
     suffix='05' if rule=='fixed' else 'youden'
     assert all(abs(v-float(ref[k+'_'+suffix]))<1e-10 for k,v in [('ACC',acc),('SEN',sen),('SPE',spe)])
    out.append(dict(task=task,fusion=mode,fold=fold,rule=rule,cutoff=float(c),C=float(ref['C']),tp=tp,fn=fn,fp=fp,tn=tn,acc=acc,sen=sen,spe=spe,ba=(sen+spe)/2,train_auc=roc_auc_score(ys,ps),inner_oof_auc=roc_auc_score(yi,pi),test_auc=roc_auc_score(y,p),control_median=float(np.median(p[y==0])),case_median=float(np.median(p[y==1])),p_min=float(p.min()),p_max=float(p.max())))
  assert len(seen)=={'asd':757,'adhd':416,'ucla':171}[task]
w=csv.DictWriter(sys.stdout,list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
