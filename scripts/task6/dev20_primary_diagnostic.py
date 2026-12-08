"""Compare raw primary FC and the original frozen primary-graph readout on the same people."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import dev20_h1 as ref

BASE = Path("/root/autodl-tmp/fc")
JOB = BASE / "runs/task6-dev20-full"
DEST = JOB / "primary-diagnostic"
INDEX = "eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6"
MANIFEST = "39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66"
CHECKPOINT = "2d8ef0abf954a911e7f314de8dfff6c64157f13d51f32cad47faddcd954a4981"


def run(task):
    assert ref.digest((JOB/"manifest.json").read_bytes())==MANIFEST
    _,rows=ref.roster(JOB,task,False)
    atlas="AAL116" if task=="asd" else "Power264"
    idx=BASE/"data/task21_scale/v21/index.private.json"
    assert ref.digest(idx.read_bytes())==INDEX
    lookup={r['dataset']+'/'+r['id']:r for r in ref.read(idx)}
    raw=[]
    for row in rows:
        assert atlas in row['atlases']
        key=lookup[row['key']]
        path=BASE/'data/coordinate_v2_task17/revision-6ibr87eg'/key['cache']
        assert ref.digest(path.read_bytes())==key['sha256']
        with np.load(path,allow_pickle=False) as z:
            fc=z['fc_'+atlas]
            assert z['valid_'+atlas].all() and np.isfinite(fc).all() and np.allclose(fc,fc.T,rtol=0,atol=1e-5)
            raw.append(fc[np.triu_indices(len(fc),1)])
    raw=np.array(raw)
    assert ref.read(JOB/'feature-status'/(task+'-binding.json'))['checkpoint_sha256']==CHECKPOINT
    allx,allowner,allmask,bank=ref.source_bank(JOB,rows)
    assert bank==ref.read(JOB/'results'/task/'done.json')['bank_sha256']
    select=np.array([a==atlas for r in rows for a in r['atlases']])
    x,owner,mask=allx[:,select,:],allowner[select],allmask[select]
    del allx
    y=np.array([r['y'] for r in rows]);ids=np.array([r['key'] for r in rows])
    folds=np.array([r['fold'] for r in rows]); assert np.array_equal(owner,np.arange(len(y)))
    weights=np.ones(len(rows))
    result=[]
    for fold in range(5):
        tr=np.flatnonzero(folds!=fold); te=np.flatnonzero(folds==fold)
        inner=ref.inner_partition(tr,y,ids)
        for source in ('raw_FC','Clean_full_H1'):
            folder=DEST/task/source; folder.mkdir(exist_ok=True,parents=True)
            out=folder/f'fold{fold}.private.json'
            if out.exists():
                old=ref.read(out)
                assert old['source_sha']==ref.digest(Path(__file__).read_bytes()) and old['people']==ids[te].tolist()
                result.append(old['summary'])
                continue
            oof={c:np.full(len(y),np.nan) for c in ref.CS}
            traces=[]
            for split,(a,b) in enumerate(inner+[(tr,te)]):
                if source=='raw_FC':
                    v,owners=raw,owner
                else:
                    z,owners,_,_=ref.transformed_views(x,owner,mask,a,b)
                    v=z.reshape(len(z),-1)
                left,right,ia,ib=ref.coordinates(v,owners,weights[owners],a,b)
                assert np.array_equal(owners[ia],a) and np.array_equal(owners[ib],b)
                if split==3:
                    best=max(ref.CS,key=lambda c:roc_auc_score(y[tr],oof[c][tr]))
                    cut=ref.threshold(y[tr],oof[best][tr])
                for c in ([best] if split==3 else ref.CS):
                    model=LogisticRegression(C=c,solver='lbfgs',max_iter=2000,tol=1e-8)
                    with warnings.catch_warnings():
                        warnings.simplefilter('error',ConvergenceWarning)
                        model.fit(left,y[a])
                    p=model.predict_proba(right)[:,1]
                    trainp=model.predict_proba(left)[:,1]
                    traces.append(dict(split=split,C=c,train=ref.metrics(y[a],trainp,.5),
                                       assessment=ref.metrics(y[b],p,.5),iterations=int(model.n_iter_[0])))
                    if split<3:oof[c][b]=p
            summary=dict(task=task,source=source,fold=fold,C=best,cut=cut,**ref.metrics(y[te],p,cut))
            ref.write(out,dict(source_sha=ref.digest(Path(__file__).read_bytes()),summary=summary,
                               seed=11,model=source,fold=fold,people=ids[te].tolist(),y=y[te].tolist(),p=p.tolist(),
                               traces=traces))
            result.append(summary)
    ref.table(DEST/task/'fold_metrics.csv',result)
    ref.write(DEST/task/'done.json',dict(n=len(rows),folds=5,checkpoint=CHECKPOINT,manifest=MANIFEST,atlas=atlas))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('task',choices=('asd','adhd','ucla'))
    os.umask(0o077)
    with threadpool_limits(limits=2):
        run(a.parse_args().task)
