"""CPU-only frozen AAL116 readout with the registered development and external cohorts."""
from collections import Counter
from functools import lru_cache
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
sys.path.insert(0, str(D/'external16'))

from run import (ATLAS_ORDER, PRIMARY, atlas_fc, bind, cohorts, fit_final, f, torch)
from metrics import balanced_bootstrap, balanced_indices, boot, evaluate_indices, intervals
from native import fit as native_lr
from protocol import read, write
from seed12_metrics import paired_draws, task_metrics

from snapshot_common116 import GROUPS, METHODS, OUT, TASKS

import numpy as np

MAP_SHA = dict(f.MAP_SHA, **{
    'COBRE__AAL116sphere': f.MAP_SHA['SZ_UCLA__AAL116sphere'],
    'COBRE__Power264': f.MAP_SHA['SZ_UCLA__Power264'],
})


@lru_cache(None)
def mapping(cell):
    name = cell.replace('/','__')
    path = f.MAP_DIR/(name+'.npy')
    f.require_digest(path, MAP_SHA[name])
    w = np.load(path,allow_pickle=False).astype(np.float64)
    assert w.ndim==2 and w.shape[1]==116 and np.isfinite(w).all() and (w>=0).all()
    den = w.sum(axis=0)
    return (w / np.maximum(den,np.finfo(w.dtype).tiny)).T, den>0


def row_views(row,index):
    return ('Power264',) if 'series' in row else tuple(index[row['key']]['atlases'])


def mapped_banks(rows, index, model, build, folder, phase, task, status, xyz, checkpoint):
    views = [row_views(r,index) for r in rows]
    cells = [(r['key'].split('/')[0], atlas) for r,ats in zip(rows,views) for atlas in ats]
    for dataset,atlas in sorted(set(cells)):
        mapping(dataset+'/'+atlas)
    summary = Counter(len(ats) for ats in views)
    banks = {}
    for atlas in sorted({a for ats in views for a in ats}):
        ix = np.flatnonzero([atlas in ats for ats in views])
        path = folder/f'{phase}-{task}-{atlas}.npy'
        identity = [rows[i]['key'] for i in ix]
        digest_path = path.with_suffix('.private.json')
        provenance = dict(checkpoint=checkpoint,keys=identity,map_sha=sorted({
            MAP_SHA[rows[i]['key'].split('/')[0]+'__'+atlas] for i in ix}))
        support = np.stack([mapping(rows[i]['key'].split('/')[0]+'/'+atlas)[1] for i in ix])
        if path.is_file() and digest_path.is_file() and read(digest_path)==provenance:
            bank = np.load(path,mmap_mode='r',allow_pickle=False)
            assert bank.shape==(len(ix),116,1024) and bank.dtype==np.float64
        else:
            status('encoding',phase,task,atlas=atlas,done=0,total=len(ix))
            temp = path.with_suffix('.partial')
            bank = np.lib.format.open_memmap(temp,mode='w+',dtype=np.float64,shape=(len(ix),116,1024))
            seen = set()
            started = time.monotonic()
            with torch.inference_mode():
                for j,i in enumerate(ix):
                    row = rows[i]
                    cell,fc,coords = atlas_fc(row,atlas,index,seen,xyz)
                    graph = build(cell,fc,coords,torch.zeros_like(fc,dtype=torch.bool),None,False)
                    z = model.encode([graph])[0].numpy()
                    w,_ = mapping(cell)
                    assert z.shape==(w.shape[1],1024) and np.isfinite(z).all()
                    bank[j] = w@z
                    if (j+1)%50==0 or j+1==len(ix):
                        status('encoding',phase,task,atlas=atlas,done=j+1,total=len(ix),
                               seconds=round(time.monotonic()-started,2))
            bank.flush()
            del bank
            temp.replace(path)
            write(digest_path,provenance)
            bank = np.load(path,mmap_mode='r',allow_pickle=False)
        banks[atlas]=ix,bank,support
    return banks, dict(summary)


def average_views(banks,n):
    result = np.zeros((n,116,1024))
    coverage = np.zeros((n,116),dtype=np.int16)
    for ix, x, support in banks.values():
        result[ix] += x
        coverage[ix] += support
    result /= np.maximum(coverage,1)[:,:,None]
    return result.reshape(n,-1)


def fit_dev(banks, ref, task, status):
    y, site, fold, keys = (np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    n = len(y)
    p = np.full(n,np.nan)
    logs = {}
    for atlas in ATLAS_ORDER[task]:
        status('fitting','dev',task,method='b',atlas=atlas)
        ix, bank, _ = banks[atlas]
        x = bank.reshape(len(ix),-1)
        gram = np.zeros((n,n))
        gram[np.ix_(ix,ix)] = x@x.T
        pred,_,logs[atlas] = native_lr(gram,y,site,fold,keys,keys,np.isin(np.arange(n),ix))
        use = ~np.isfinite(p) & np.isfinite(pred)
        p[use] = pred[use]
    status('fitting','dev',task,method='R')
    x = average_views(banks,n)
    r,_,logs['R'] = native_lr(x@x.T,y,site,fold,keys,keys,np.ones(n,dtype=bool))
    assert np.isfinite(p).all() and np.isfinite(r).all()
    return {'b':p,'R':r},logs


def fit_external(dev_banks, test_banks, train, test, head, task, status):
    p = np.full(len(test),np.nan)
    logs = {}
    for atlas in ATLAS_ORDER[head]:
        if atlas not in test_banks:
            continue
        status('fitting','external',task,method='b',atlas=atlas)
        a,x,_ = dev_banks[atlas]
        b,z,_ = test_banks[atlas]
        features = np.concatenate((x,z)).reshape(len(a)+len(b),-1)
        pred,c,rec = fit_final(features,[train[i] for i in a],[test[i] for i in b],head=='adhd')
        logs[atlas] = dict(C=c,fit=rec)
        use = ~np.isfinite(p[b])
        p[b[use]] = pred[use]
    status('fitting','external',task,method='R')
    features = np.concatenate((average_views(dev_banks,len(train)),average_views(test_banks,len(test))))
    r,c,rec = fit_final(features,train,test,head=='adhd')
    logs['R'] = dict(C=c,fit=rec)
    assert np.isfinite(p).all() and np.isfinite(r).all()
    return {'b':p,'R':r},logs


def dev_scores(pred,ref):
    anchor = task_metrics(ref,ref['p'])
    points = {}
    draws = {}
    for method,p in pred.items():
        raw = task_metrics(ref,p)
        delta = raw-anchor
        samples = paired_draws({**ref,'p':p},ref)[:,:2]
        points[method] = dict(metrics=raw.tolist(),ref=anchor.tolist(),delta=delta[:2].tolist(),
                              ci95=intervals(samples))
        draws[method] = samples
    return {'dev':points},{f'dev_{k}':v for k,v in draws.items()}


def external_scores(pred,ref,test):
    p = {**pred,'native':np.asarray(ref['p'])}
    original,full = boot(test,p)
    y = np.asarray(ref['y'])
    ix = balanced_indices(y)
    balanced = evaluate_indices(y,p,ix)
    paired = evaluate_indices(y,p,balanced_bootstrap(ix))
    points = {'original':{},'balanced':{}}
    saved = {}
    for version in points:
        values = ({k:v[0] for k,v in full.items()} if version=='original' else
                  {k:v.mean(axis=0) for k,v in balanced.items()})
        series = {k:v[1:] for k,v in full.items()} if version=='original' else paired
        for k in METHODS:
            diff = (values[k]-values['native'])[:2]
            dd = (series[k]-series['native'])[:,:2]
            points[version][k] = dict(metrics=values[k].tolist(),ref=values['native'].tolist(),
                                      delta=diff.tolist(),ci95=intervals(dd),
                                      metric_ci95=original[k]['ci95'] if version=='original'
                                      else intervals(balanced[k]),n=len(y) if version=='original' else ix.shape[1])
            saved[f'{version}_{k}'] = dd
            if version=='balanced':
                saved[f'balanced_metrics_{k}'] = balanced[k]
    return points,saved


def finish(folder, phase, task, ref, pred, outputs, draws, logs, coverage, sha):
    name = f'{phase}-{task}'
    write(folder/f'{name}.private.json',dict(keys=ref['keys'],y=ref['y'],
          sites=ref.get('site',ref.get('sites')),fold=ref.get('fold'),
          checkpoint=sha,threshold=.5,p={k:p.tolist() for k,p in pred.items()},fit=logs))
    cache = folder/f'{name}-bootstrap.private.npz'
    temp = cache.with_suffix('.next.npz')
    np.savez_compressed(temp,**draws)
    temp.replace(cache)
    write(folder/f'{name}.json',dict(output=outputs,n=len(ref['keys']),coverage=coverage,
                                    checkpoint=sha,completed_at=int(time.time())))


def work(tag):
    folder=OUT/tag
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def status(state,phase=None,task=None,**fields):
            write(folder/'status.json',dict(state=state,phase=phase,task=task,time=int(time.time()),**fields))

        status('checking')
        try:
            train, external, index, _ = cohorts()
            model, build, ck, path, _ = bind(tag)
            complete = read(D/'eval'/tag/'complete.json')
            sha = f.digest(path)
            assert complete['sha']==sha and ck['epoch']==20 and ck['config']['seed']==int(tag.split('-s')[1][:2])
            assert len(model.layers)==1
            adhd=next(r for r in train['adhd'] if 'Power264' in row_views(r,index))
            _,_,xyz = atlas_fc(adhd,'Power264',index,set(),None)
            for task in TASKS:
                # Reuse private projected development features for the linked external tasks.
                if (folder/f'dev-{task}.json').is_file():
                    continue
                ref = read(D/'eval'/tag/f'{task}.private.json')
                original = read(D/'eval/B11'/f'{task}.private.json')
                assert all(ref[k]==original[k] for k in ('keys','fold','site','y'))
                registered = read(D/'eval'/tag/f'{task}.json')
                np.testing.assert_allclose(task_metrics(ref,ref['p'])[:2],
                                           [registered['auc'],registered['acc']],atol=1e-12,rtol=0)
                rows = train[task]
                assert all(ref[k]==[row[field] for row in rows] for k,field in (
                    ('keys','key'),('y','y'),('fold','fold')))
                banks,cov = mapped_banks(rows,index,model,build,folder,'dev',task,status,xyz,sha)
                pred,logs = fit_dev(banks,ref,task,status)
                scores,draws = dev_scores(pred,ref)
                if tag=='C3ns-s11-half':
                    audit = read(D/'task21'/f'C2-{task}.json')['aal116']
                    np.testing.assert_allclose(scores['dev']['b']['metrics'],audit['metrics'],atol=1e-12,rtol=0)
                finish(folder,'dev',task,ref,pred,scores,draws,logs,{'dev':cov},sha)
            for task in PRIMARY:
                if (folder/f'external-{task}.json').is_file():
                    continue
                head = 'adhd' if task=='nyu' else task
                train_rows,test_rows = train[head],external[task]
                ref_folder = D/'external16/scores'/tag
                ref=read(ref_folder/f'{task}.private.json')
                assert ref['threshold']==.5 and ref['model']==tag and ref['cohort']==task
                assert all(ref[k]==[row[field] for row in test_rows] for k,field in (
                    ('keys','key'),('y','y'),('sites','site')))
                native,_ = boot(test_rows,{'native':np.asarray(ref['p'])})
                np.testing.assert_allclose(native['native']['metrics'],read(ref_folder/f'{task}.json')['metrics'],
                                           atol=1e-12,rtol=0)
                a,a_cov = mapped_banks(train_rows,index,model,build,folder,'dev',head,status,xyz,sha)
                b,b_cov = mapped_banks(test_rows,index,model,build,folder,'external',task,status,xyz,sha)
                pred,logs = fit_external(a,b,train_rows,test_rows,head,task,status)
                scores,draws = external_scores(pred,ref,test_rows)
                finish(folder,'external',task,ref,pred,scores,draws,logs,{'dev':a_cov,'external':b_cov},sha)
        except Exception as exc:
            previous = read(folder/'status.json')
            status('failed',previous.get('phase'),previous.get('task'),error=type(exc).__name__)
            raise
        status('complete')


if __name__=='__main__':
    os.umask(0o077)
    torch.set_num_threads(1)
    failures=[]
    for tag in sys.argv[1:]:
        try:
            work(tag)
        except Exception:
            traceback.print_exc()
            failures.append(tag)
    sys.exit(bool(failures))
