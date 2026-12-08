"""Matched-person R4 head diagnostics. All inputs and individual predictions stay on AutoDL."""
import csv
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import mlp45
import readout45 as r

ROOT = r.b / 'heads29'
ARM = 'D1024-2L'
SIZES = dict(asd=874, adhd=321, sz_cobre=127, sz_ucla=171, sz_pooled=298)
METHODS = ('LR','Linear-0.2','Linear-0.4','Linear-0.5','MLP-0.2','MLP-0.4','MLP-0.5')


def read(p):
    return json.loads(p.read_text())


def metrics(y, p, cut):
    hard = p >= cut
    return dict(AUC=roc_auc_score(y,p), ACC=np.mean(hard==y), SEN=np.mean(hard[y==1]), SPE=np.mean(~hard[y==0]))


def saved(rows, task, protocol, method, blocks):
    path = r.b/'private/probabilities/slots45'/ARM/task/protocol/(method+'.csv')
    with path.open() as f:
        rec = list(csv.DictReader(f))
    by_id = {v['person']:v for v in rec}
    assert len(by_id)==len(rec)==sum(map(len,blocks))
    out=[]
    for i,te in enumerate(blocks):
        batch=[by_id[rows[j]['key']] for j in te]
        assert all(int(v['fold'])==i and int(v['y'])==rows[j]['y'] for j,v in zip(te,batch))
        out.append(np.array([float(v['prob']) for v in batch]))
    return out


def audit(task):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cache=ROOT/'cache'/ARM
    if not (cache/(task+'.json')).exists():
        r.run(ARM,[task],gram_out=cache)
    rows,folds=r.study.cohort(task)
    assert len(rows)==len({x['key'] for x in rows})==SIZES[task]
    y=np.array([x['y'] for x in rows])
    assert sorted(np.concatenate(folds).tolist())==list(range(len(y))) and len(folds)==5
    plans={'fivefold':folds}
    if task=='asd':
        site=np.flatnonzero([x['site'] in ('UM_1','YALE') for x in rows]);assert len(site)==156
        plans['UM1-YALE']=[site]
    ref=read(r.b/'slots45'/ARM/(task+'.json'))
    private=ROOT/'private'/task;private.mkdir(parents=True,exist_ok=True)
    aggregate=ROOT/'aggregate'/task;aggregate.mkdir(parents=True,exist_ok=True)
    for view in ('flat','slots'):
        g=np.load(cache/f'{task}-{view}-gram.npy',mmap_mode='r')
        n=len(y);v=1 if view=='flat' else len(r.study.atlases(task))
        assert g.shape==(v*n,v*n)
        for protocol,blocks in plans.items():
            blocks=[np.asarray(te) for te in blocks]
            for head in METHODS:
                name=f'{view}-{head}-{protocol}'
                dest=aggregate/(name+'.json')
                if dest.exists():continue
                trace=[];predictions=[];fold_stats=[]
                method=view if head=='LR' else view+'-'+head
                if head=='LR' or head in ('MLP-0.2','MLP-0.5'):
                    report=ref[method][protocol]
                    trace=report['losses']
                    predictions=saved(rows,task,protocol,method,blocks)
                    cuts=read(r.b/'seeds29/replay'/ARM/f'{task}-{method}-{protocol}-cuts.json')
                else:
                    def capture(i,te,p):
                        np.testing.assert_array_equal(te,blocks[i])
                        predictions.append(p)
                    report=mlp45.evaluate(g,y,blocks,v,float(head.split('-')[1]),capture,
                                          linear_only=head.startswith('Linear'))
                    trace=report['losses'];cuts=[t['threshold'] for t in trace]
                    r.write(private/(name+'-raw-loss.json'),trace)
                records=[]
                for i,(te,p,cut,log) in enumerate(zip(blocks,predictions,cuts,trace,strict=True)):
                    tr=np.setdiff1d(np.arange(n),te)
                    assert log['fold']==i and len(tr)==log['n_train'] and len(te)==log['n_test']
                    result=metrics(y[te],p,cut)
                    if head=='LR':
                        C=log['C'];assert C in (.01,1.,100.)
                        src=np.concatenate([tr+j*n for j in range(v)])
                        dst=np.concatenate([te+j*n for j in range(v)])
                        *_,a,z=r.coordinates(g,src,dst)
                        model=LogisticRegression(C=C,max_iter=600).fit(a,y[src%n])
                        np.testing.assert_array_equal(model.predict_proba(z)[:,1].reshape(v,-1).mean(0),p)
                        train=model.predict_proba(a)[:,1].reshape(v,-1).mean(0)
                        result.update(C=C,boundary='lower' if C==.01 else 'upper' if C==100 else 'interior')
                        train_auc=roc_auc_score(y[tr],train)
                    else:
                        train_auc=log['refit_trace'][-1]['train_AUROC']
                    result.update(fold=i,train_AUC=train_auc,gap=train_auc-result['AUC'])
                    fold_stats.append(result)
                    records.extend([(rows[j]['key'],i,int(y[j]),float(prob),float(cut)) for j,prob in zip(te,p)])
                # Reconcile all four pooled metrics against the original scoring code.
                arr=np.asarray([row[2:] for row in records],float)
                combined=metrics(arr[:,0],arr[:,1],arr[:,2])
                for k,old in [('AUC','AUROC'),('ACC','ACC'),('SEN','sensitivity'),('SPE','specificity')]:
                    np.testing.assert_allclose(combined[k],report[old],rtol=0,atol=1e-12)
                r.write(private/(name+'-predictions.json'),records)
                r.write(dest,dict(encoder=ARM,task=task,view=view,head=head,protocol=protocol,
                                  n=len(records),folds=fold_stats))
                print(task,name,'verified',flush=True)


if __name__=='__main__':
    os.umask(0o077)
    audit(sys.argv[1])
