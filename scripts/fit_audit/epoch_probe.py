"""Frozen development probes for E2 pretraining epochs; same rosters and folds throughout."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from sklearn.metrics import log_loss,roc_auc_score
import os,sys,subprocess

base=Path('/root/autodl-tmp/fc/runs/arch25')
root=base/'epoch_probe'
if len(sys.argv)>1:
    import screen as s
    import grid_extract as ex
    epoch,task=int(sys.argv[1]),sys.argv[2]
    path=base/f'E2/train/epoch_{epoch:03}.pt'
    ck=torch.load(path,map_location='cpu',weights_only=False)
    cfg=ck['config']
    assert cfg==s.config('E2') and ck['step']==4113*epoch and len(ck['history'])==epoch
    if epoch!=20:
        with patch.object(ex.engine,'build_model',s.ScreenModel),patch.object(ex.engine,'graph',s.graph):
            ex.extract_checked(f'E2_epoch{epoch}',task,False,path,cfg,ck,root)
    sys.exit(0)
import classify as c
from statistics24 import linear

torch.set_num_threads(1)
history=json.loads((base/'E2/train/epochs.json').read_text())['history']
root.mkdir(exist_ok=True)
for epoch in (20,5,10,15):
    for task in c.TASKS:
        out=root/f'epoch{epoch}-{task}.json'
        if out.exists():continue
        env={**os.environ,'PYTHONPATH':os.environ['EXTRACT_PATH']}
        subprocess.run([sys.executable,__file__,str(epoch),task],env=env,check=True)
        folder=base/'private/E2'/task
        rows=c.read(c.PRIVATE/(task+'.json'))
        y=np.array([r['y'] for r in rows])
        metrics=[];oof=np.full(len(y),np.nan);seen=np.zeros(len(y),int)
        if epoch!=20:
            name=f'E2_epoch{epoch}'
            feature=root/'private'/name/task/'features.npy'
            assert c.read(feature.parent/'features.json')['roster']==c.read(folder/'features.json')['roster']
            x=np.load(feature,mmap_mode='r')
        for i in range(5):
            with np.load(folder/f'fold{i}.npz') as z:
                tr,te=z['tr'],z['te']
                assert np.array_equal(tr,np.setdiff1d(np.arange(len(y)),te))
                if epoch==20:
                    pred=z['test'];inner=z['inner']
                    replay=c.read(base/'fit_audit/results'/f'{task}-{i}.json')['replayed_original']
                    train_loss=replay['train_loss']
                else:
                    p,pars=linear(x,y,tr,np.r_[te,tr],c.exp.nested(rows,tr),False,False)
                    pred=p[:len(te),1];train_loss=log_loss(y[tr],p[len(te):,1])
                    inner=c.innerprob(x,rows,y,tr,pars['regularization'])
                oof[te]=pred;seen[te]+=1
                metrics.append(dict(fold=i,train_loss=train_loss,inner_loss=log_loss(y[tr],inner),outer_loss=log_loss(y[te],pred),outer_AUROC=roc_auc_score(y[te],pred)))
        assert (seen==1).all()
        report=dict(epoch=epoch,task=task,n=len(y),folds=metrics,AUROC=roc_auc_score(y,oof),outer_loss=log_loss(y,oof),val_reconstruction_MSE=history[epoch-1]['v21']['all']['MSE'])
        if epoch==20:np.testing.assert_allclose(report['AUROC'],c.read(base/'reports/E2.json')[task]['AUROC'])
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(report,allow_nan=False));tmp.replace(out)
        print(epoch,task,report['AUROC'],flush=True)
