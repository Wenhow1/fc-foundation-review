"""Same-roster public AAL116 readouts and registered Task 22 promotion gates."""
import fcntl
import os
import sys
from pathlib import Path
import time
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

import numpy as np
from frozen_checkpoint import bind
from common116 import ATLAS_ORDER, cohorts, mapped_banks, native_lr, paired_draws, task_metrics
from external16.protocol import digest, read, write
from task22.reconstruction import rest_errors, validation_errors
from task22.registry import ALLV, CAP25, CONTINUATIONS, DEPTH, JOBS, LR_JOBS, MODEL, OUT, Z5, Z_GATES, status

from task22.zscore import normalize, on_input

TASKS = ('asd','adhd','ucla')


def progress(phase, **fields):
    write(OUT/'readout-progress.json',dict(state=phase,**fields))


def reference(task):
    return read(Q/'eval'/MODEL/f'{task}.private.json')


def fit_b(banks, ref, task):
    y,site,fold,keys = (np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    n = len(y)
    p = np.full(n,np.nan)
    logs = {}
    for atlas in ATLAS_ORDER[task]:
        ix,bank,_ = banks[atlas]
        x = bank.reshape(len(ix),-1)
        gram = np.zeros((n,n))
        gram[np.ix_(ix,ix)] = x@x.T
        pred,_,logs[atlas] = native_lr(gram,y,site,fold,keys,keys,np.isin(np.arange(n),ix))
        take = ~np.isfinite(p) & np.isfinite(pred)
        p[take] = pred[take]
    assert np.isfinite(p).all()
    return p.tolist(),logs


def score_folder(tag, standardized):
    return D/'private'/(tag+'-zspace' if standardized and tag!=Z5 else tag)


def scored(tag, standardized=False, notify=progress):
    model,build,checkpoint,path,_ = bind(tag)
    sha = digest(path)
    folder = score_folder(tag,standardized)
    transform = normalize if standardized else None
    rec_path = folder/'recon.private.json'
    if rec_path.is_file():
        assert read(rec_path)['sha']==sha
    else:
        notify('reconstruction',model=tag)
        e,den = rest_errors(model,build,transform=transform)
        if standardized:
            from task22.zscore_reference import denominator
            den = denominator()
        vals = validation_errors(model,build,'unmasked',None,transform=transform)
        write(rec_path,dict(sha=sha,rest=e.tolist(),den=den.tolist(),mse=vals.tolist(),
                            space='z-score' if standardized else 'native'))
    if standardized:
        build = on_input(build)
    dev,_,index,_ = cohorts()
    for task in TASKS:
        receipt = folder/f'{task}.private.json'
        if receipt.is_file():
            assert read(receipt)['sha']==sha
            continue
        ref = reference(task)
        bykey = {r['key']:r for r in dev[task]}
        rows = [bykey[k] for k in ref['keys']]
        assert [r['y'] for r in rows]==ref['y'] and [r['fold'] for r in rows]==ref['fold']
        def report(phase,scope,t,**kw):
            notify(phase,model=tag,task=t,**kw)
        banks,_ = mapped_banks(rows,index,model,build,folder,'dev',task,report,None,sha)
        pred,logs = fit_b(banks,ref,task)
        write(receipt,dict({k:ref[k] for k in ('keys','fold','site','y')},sha=sha,p=pred,fit=logs))
        # Banks can be rebuilt from the signed checkpoint. Keep probabilities and fit losses.
        for p in folder.glob(f'dev-{task}-*.npy'):
            p.unlink()


def anchors(tag):
    if tag in CONTINUATIONS:
        return (CONTINUATIONS[tag],)
    if tag in DEPTH:
        return ('C2',)
    if tag in Z_GATES:
        return (MODEL,'J5-eq-half')
    if tag in LR_JOBS:
        return (MODEL,)
    return ('C3ns-long-half','J5-full-half')


def compare(tag, publish=True, notify=progress):
    standardized = tag==Z5
    scored(tag,standardized,notify)
    refs = anchors(tag)
    for anchor in refs:
        scored(anchor,standardized,notify)
    folder = score_folder(tag,standardized)
    rec = read(folder/'recon.private.json')
    e,den,mse = (np.asarray(rec[k]) for k in ('rest','den','mse'))
    rest = float(100*(1-e.mean()/den.mean()))
    draw = np.random.default_rng(11).integers(0,72,(2000,72))
    versions = {}
    for anchor in refs:
        other = score_folder(anchor,standardized)
        r = read(other/'recon.private.json')
        np.testing.assert_array_equal(r['den'],den)
        delta = 100*(np.asarray(r['rest'])-e)
        mse_difference=mse-r['mse']
        out = dict(rest_delta=float(delta.mean()/den.mean()),
                   rest_ci=np.quantile(delta[draw].mean(1)/den[draw].mean(1),(.025,.975)).tolist(),
                   mse_delta=float(mse_difference.mean()),tasks={})
        if tag in CAP25:
            assert mse_difference.shape==(191,)
            samples=np.random.default_rng(11).integers(0,191,(2000,191))
            out['mse_reference']=float(np.mean(r['mse']))
            out['mse_ci']=np.quantile(mse_difference[samples].mean(1),(.025,.975)).tolist()
        for task in TASKS:
            a,b = (read(p/f'{task}.private.json') for p in (folder,other))
            assert all(a[k]==b[k] for k in ('keys','fold','site','y'))
            score = task_metrics(a,a['p'])
            out['tasks'][task] = dict(n=len(a['p']),metrics=score.tolist(),
                delta=(score-task_metrics(b,b['p'])).tolist(),
                ci=np.quantile(paired_draws(a,b),(.025,.975),axis=0).T.tolist())
            if tag in CAP25:
                out['tasks'][task]['reference']=task_metrics(b,b['p']).tolist()
        versions[anchor] = out
    result = dict(complete=True,model=tag,rest=rest,mse=float(mse.mean()),anchors=versions)
    if standardized:
        # Main gate compares outcomes on the same z-target and z-input. Also archive
        # the end-to-end development comparison against the current native-FC toolchain.
        result['denominator'] = float(den.mean())
        native={}
        for task in TASKS:
            target=read(folder/f'{task}.private.json')
            current=read(Q/'common116'/MODEL/f'dev-{task}.private.json')
            assert all(target[k]==current[k] for k in ('keys','fold','y'))
            assert target['site']==current['sites']
            comparator=dict(target,p=current['p']['b'])
            a,b=(task_metrics(v,v['p']) for v in (target,comparator))
            native[task]=dict(n=len(target['p']),ref=b.tolist(),metrics=a.tolist(),delta=(a-b).tolist(),
                       ci=np.quantile(paired_draws(target,comparator),(.025,.975),axis=0).T.tolist())
        result['current_native_development'] = native
    if tag in Z_GATES:
        clean,abcd = (versions[a] for a in refs)
        result['rest_rule'] = clean['rest_delta']>=0 or (abcd['rest_delta']>0 and abcd['rest_ci'][0]>0)
        result['auc_rule'] = all(t['ci'][0][1]>=0 for a in versions.values() for t in a['tasks'].values())
        result['promote'] = result['rest_rule'] and result['auc_rule']
    if tag in DEPTH:
        result['stop'] = rest>=25.
    if publish:
        write(OUT/f'{tag}-gate.json',result)
    return result


def main():
    os.umask(0o077)
    with (D/'readout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            planned = [tag for tag in JOBS if tag not in (*CAP25,ALLV) and status(tag)=='complete']
            for tag in planned:
                if tag==Z5 and not (OUT/'zscore-reference.json').is_file():
                    continue
                if any((OUT/f'{tag}-{end}.json').is_file() for end in ('gate','error')):
                    continue
                try:
                    compare(tag)
                except Exception as exc:
                    traceback.print_exc()
                    write(OUT/f'{tag}-error.json',dict(reason=type(exc).__name__))
            time.sleep(30)


if __name__=='__main__':
    main()
