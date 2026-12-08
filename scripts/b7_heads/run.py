import argparse
import os
import time
import sys
import traceback

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from data_b7 import ARMS,TASKS,RUN,cohort,directory,prepare,h1,save,read,dump,exp,digest
from heads import GRIDS,svm_scores,mlp_scores


def fit(t,a,group,k):
    folder=directory(t,a)
    selected=["H5"] if group=="mlp" else ["H2","H3","H4"]
    if all((folder/head/f"fold{k}.npz").exists() for head in selected):return
    rows,y=cohort(t)
    x=np.load(read(folder/"binding.json")["path"],mmap_mode="r")
    with np.load(h1(t,a,k)) as z:tr,te=z["tr"],z["te"]
    grid={h:GRIDS[h] for h in selected}
    def predict(l,r,params,tag):
        if group=="mlp":return mlp_scores(x,y,rows,l,r,params["H5"],folder/"init"/f"fold{k}"/tag)
        return svm_scores(x,y,l,r,params)
    sums={h:np.zeros(len(cs)) for h,cs in grid.items()}
    inner={h:np.full((len(cs),len(y)),np.nan) for h,cs in grid.items()}
    for i,(l,r) in enumerate(exp.nested(rows,tr)):
        assert not np.intersect1d(l,r).size and np.array_equal(np.union1d(l,r),tr)
        preds=predict(l,r,grid,f"inner{i}")
        for h,p in preds.items():
            inner[h][:,r]=p
            sums[h]+=np.array([roc_auc_score(y[r],s) for s in p])
    best={h:int(vals.argmax()) for h,vals in sums.items()}
    preds=predict(tr,te,{h:[grid[h][j]] for h,j in best.items()},"final")
    for h,j in best.items():
        inn,p=inner[h][j,tr],preds[h][0]
        assert np.isfinite(inn).all() and np.isfinite(p).all()
        save(folder/h/f"fold{k}.npz",tr=tr,te=te,inner=inn,test=p,choice=j)


def lane(command):
    completed=0;failed=[]
    logfile=RUN/(command+".json")
    for t in TASKS:
        for a in ARMS:
            status=dict(task=t,arm=a,completed=completed,failures=failed)
            try:
                if command=="prepare":
                    dump(logfile,dict(state="running",**status));prepare(t,a);completed+=1;continue
                while not (directory(t,a)/"binding.json").exists():
                    if (directory(t,a)/"prepare.failed").exists():raise RuntimeError("feature preparation failed")
                    time.sleep(5)
                for k in range(5):
                    dump(logfile,dict(state="running",fold=k,**status,finished_folds=completed))
                    start=time.monotonic();fit(t,a,command,k)
                    print(t,a,k,round(time.monotonic()-start,2),flush=True);completed+=1
            except Exception:
                traceback.print_exc()
                failed.append(t+"/"+a)
                if command=="prepare":(directory(t,a)/"prepare.failed").touch()
    dump(logfile,dict(state="incomplete" if failed else "complete",completed=completed,failures=failed))
    return not failed


if __name__=="__main__":
    assert os.getpriority(os.PRIO_PROCESS,0)>0 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    if len(sys.argv)>2:
        t,a,k=sys.argv[2:];prepare(t,a);fit(t,a,sys.argv[1],int(k))
    else:sys.exit(0 if lane(sys.argv[1]) else 1)
