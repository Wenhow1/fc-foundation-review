"""Task 30 repaired reference fits. Stage checkpoints are local to the server."""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from build import exp
from common import FC, read
from cohorts import digest
from metrics40 import youden
from preflight import data
from worker import get_model, forward, predict
from raw import ARCH, ROOT, dump, evaluate


def fit(method, views, y, ids, val, fold, epochs, folder, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    model = get_model(method, None, len(views[0][0]), 11)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    last = folder/'last.pt'
    history = []
    if last.exists():
        ck = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'])
        history = ck['history']
        del ck
    for epoch in range(len(history)+1, epochs+1):
        start = time.monotonic()
        order = np.random.default_rng(24000+fold*100+epoch).permutation(ids)
        model.train()
        for batch in np.array_split(order, max(1, len(order)//4)):
            opt.zero_grad(set_to_none=True)
            target = torch.as_tensor(y[batch], dtype=torch.long)
            loss = F.cross_entropy(forward(model, views, batch, 'cpu'), target)
            if method == 'braingnn':
                loss = loss + model.auxiliary(target, False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        point = dict(epoch=epoch, train=evaluate(y[ids], predict(model, views, ids, 'cpu')[:, 1]))
        if val is not None:
            point['val'] = evaluate(y[val], predict(model, views, val, 'cpu')[:, 1])
        point['seconds'] = time.monotonic()-start
        history.append(point)
        while shutil.disk_usage(folder).free < 2*1024**3:
            dump(folder/'state.json', dict(state='waiting_for_disk', epoch=epoch))
            time.sleep(120)
        tmp = folder/'checkpoint.tmp'
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), history=history), tmp)
        tmp.replace(last)
        names = []
        if val is not None and epoch == 1+int(np.argmax([r['val']['auc'] for r in history])):
            names.append('best.pt')
        if epoch%5 == 0 or epoch == epochs or smoke:
            names.append(f'epoch_{epoch:03}.pt')
        for name in names:
            link = folder/'link.tmp'
            link.unlink(missing_ok=True)
            os.link(last, link)
            link.replace(folder/name)
        dump(folder/'state.json', dict(epoch=epoch, history=history, method=method, seed=11))
        assert read(folder/'state.json')['epoch'] == epoch
    return model, history


def run(task, method, smoke):
    spec, rows, parts, views = data(task)
    y = np.array([r['y'] for r in rows])
    keys = np.array([r['key'] for r in rows])
    if task == 'adhd':
        fix = FC/'runs/task30_adhd_single'
        index = fix/'private/index.json'
        assert digest(index) == read(fix/'source.json')['index_sha256']
        corrected = read(index)
        assert len(set(keys).intersection(corrected)) == 114 == len(corrected)
        for i,k in enumerate(keys):
            if k in corrected:
                ref = corrected[k]
                p = fix/'private'/ref['file']
                assert digest(p) == ref['sha256']
                views[i] = (torch.from_numpy(np.load(p, allow_pickle=False)), *views[i][1:])
    splits = []
    for k,part in enumerate(parts):
        with np.load(ARCH/'private/E2'/task/f'fold{k}.npz') as z:
            np.testing.assert_array_equal(z['te'],part)
            np.testing.assert_array_equal(z['tr'],np.setdiff1d(np.arange(len(y)),part))
            splits.append((str(k),z['tr'],z['te']))
    if task=='asd':
        path=ARCH/'private/sites.json'
        assert digest(path)=='7725225fa856ca207186ec2802cbd8a618421fa94ed0b059ade670f31ddf57a4'
        m=read(path)['asd']
        assert [(r['key'],r['y']) for r in rows]==[(k,label) for k,label,_ in m]
        tr,te=[np.flatnonzero([v[2]==s for v in m]) for s in ('train','test')]
        assert len(te)==160
        splits.append(('site',tr,te))
    for k,(split,tr,te) in enumerate(splits):
        folder=Path('/root/task3-cpu-fits')/('smoke' if smoke else 'formal')/task/method/split
        result=ROOT/('smoke' if smoke else 'private')/task/method
        result.mkdir(parents=True,exist_ok=True)
        receipt=result/(split+'.json')
        target=result/(split+'.npz')
        if receipt.exists() and target.exists() and read(receipt)['sha256']==digest(target):
            continue
        left,right=list(exp.nested(rows,tr))[0]
        if smoke:
            def subset(ids):
                return np.concatenate([ids[y[ids]==label][:2] for label in (0,1)])
            left,right,te=map(subset,(left,right,te))
            tr=np.r_[left,right]
            fit(method,views,y,left,right,k,1,folder/'validation',True)
        _,hist=fit(method,views,y,left,right,k,2 if smoke else 30,folder/'validation',smoke)
        best=1+int(np.argmax([r['val']['auc'] for r in hist]))
        model=get_model(method,None,len(views[0][0]),11)
        model.load_state_dict(torch.load(folder/'validation/best.pt',weights_only=False)['model'])
        cut=float(youden(y[right],predict(model,views,right,'cpu')[:,1]))
        del model
        model,_=fit(method,views,y,tr,None,k,best,folder/'refit',smoke)
        p=predict(model,views,te,'cpu')[:,1]
        h=p>=cut
        with target.with_suffix('.tmp').open('wb') as f:
            np.savez(f,keys=keys[te],y=y[te],p=p,te=te,tr=tr,method=method,fold=split)
        target.with_suffix('.tmp').replace(target)
        dump(receipt,dict(roster=spec['roster_sha256'],sha256=digest(target),method=method,seed=11,fold=split,
                          epoch=best,threshold=cut,test=evaluate(y[te],p),acc=float(np.mean(h==y[te])),
                          sen=float(h[y[te]==1].mean()),spe=float((~h[y[te]==0]).mean()),single_class=bool(h.all() or not h.any())))
        print(task,method,split,'complete',flush=True)
        if smoke: break


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task')
    parser.add_argument('method',choices=['bnt','brainnetcnn','braingnn'])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    run(args.task,args.method,args.smoke)
