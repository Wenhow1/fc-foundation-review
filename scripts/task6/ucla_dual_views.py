"""Paired UCLA atlas ablation on fixed Clean E20 readouts. Private inputs stay on AutoDL."""
import argparse
import fcntl
import os
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import dev20_h1 as h
import dev20_primary_diagnostic as primary
from fullwidth_compare import METRICS, metrics, resampled

ROOT = Path(__file__).resolve().parent
JOB = primary.JOB
ATLASES = ('AAL116sphere', 'Power264')
BANK = '329100611d8d7c576c46f871f1c25f11e9933a62f56666809de7bb2cf690ad36'
REF_SOURCE = 'f73f8f6384b983f675f4538ef2e5182a7213cf9594e184bd06af1526a46d68d1'


def inputs():
    assert h.digest((JOB/'manifest.json').read_bytes()) == primary.MANIFEST
    assert h.read(JOB/'feature-status/ucla-binding.json')['checkpoint_sha256'] == primary.CHECKPOINT
    _, rows = h.roster(JOB, 'ucla', False)
    assert len(rows) == 171 and all(tuple(r['atlases']) == ATLASES for r in rows)
    ids = np.array([r['key'] for r in rows])
    y = np.array([r['y'] for r in rows])
    folds = np.array([r['fold'] for r in rows])
    assert y.sum() == 50 and all(k.startswith('SZ_UCLA/') for k in ids)
    x, owner, support, signature = h.source_bank(JOB, rows)
    assert signature == BANK and np.array_equal(owner, np.repeat(np.arange(171), 2))
    index = primary.BASE/'data/task21_scale/v21/index.private.json'
    assert h.digest(index.read_bytes()) == primary.INDEX
    lookup = {r['dataset']+'/'+r['id']: r for r in h.read(index)}
    raw = {a: [] for a in ATLASES}
    for key in ids:
        entry = lookup[key]
        path = primary.BASE/'data/coordinate_v2_task17/revision-6ibr87eg'/entry['cache']
        assert h.digest(path.read_bytes()) == entry['sha256']
        with np.load(path, allow_pickle=False) as archive:
            for atlas in ATLASES:
                fc = archive['fc_'+atlas]
                assert archive['valid_'+atlas].all() and np.isfinite(fc).all()
                assert np.allclose(fc, fc.T, atol=1e-5, rtol=0)
                raw[atlas].append(fc[np.triu_indices(len(fc),1)])
    raw = {a: np.stack(raw[a]) for a in ATLASES}
    views = x.transpose(1,0,2).reshape(171,2,116,1024)
    mask = support.reshape(171,2,116)
    assert np.all(mask == mask[:1])  # fixed atlas coverage for UCLA
    return ids, y, folds, raw, views, mask


def fit(left, right, y, c):
    lr = LogisticRegression(C=c, max_iter=2000, tol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        lr.fit(left, y)
    return lr.predict_proba(left)[:,1], lr.predict_proba(right)[:,1], int(lr.n_iter_[0])


def single(values, y, ids, tr, te):
    owner = np.arange(len(y))
    preds = {c: np.full(len(y), np.nan) for c in h.CS}
    trace = []
    for k, (a,b) in enumerate(h.inner_partition(tr,y,ids) + [(tr,te)]):
        left,right,i,j = h.coordinates(values, owner, np.ones(len(y)), a,b)
        assert np.array_equal(i,a) and np.array_equal(j,b)
        if k == 3:
            chosen = max(h.CS, key=lambda c: roc_auc_score(y[tr], preds[c][tr]))
        for c in ([chosen] if k == 3 else h.CS):
            train,p,steps = fit(left,right,y[a],c)
            trace.append(dict(split=k,C=c,iterations=steps,fit=h.metrics(y[a],train,.5),
                              assessed=h.metrics(y[b],p,.5)))
            if k < 3:
                preds[c][b] = p
    return p, trace


def fold_readout(fold, data):
    ids,y,folds,raw,v,m = data
    tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    reference = h.read(JOB/'region-width-check/ucla'/f'fold{fold}.private.json')
    assert reference['source'] == REF_SOURCE and reference['bank'] == BANK
    assert reference['ids'] == ids[te].tolist() and reference['y'] == y[te].tolist()
    # Reproduce the original R head, then restrict only the held-out person's available atlas.
    flat = v.reshape(-1,116,1024).transpose(1,0,2)
    selected = np.repeat(folds != fold,2)
    center = (flat[:,selected].sum(1,dtype=np.float64) /
              m[tr].sum((0,1)).clip(1)[:,None]).astype(np.float32)
    fused = v.sum(1) / m.sum(1).clip(1)[:,:,None].astype(np.float32)
    dual = (fused-center) * m.any(1)[:,:,None]
    blocks = [dual[tr], dual[te]] + [(v[te,i]-center)*m[te,i,:,None] for i in range(2)]
    values = np.concatenate(blocks).reshape(len(tr)+3*len(te),-1)
    owner = np.arange(len(values))
    left,right,_,_ = h.coordinates(values,owner,np.ones(len(owner)),owner[:len(tr)],owner[len(tr):])
    train,test,steps = fit(left,right,y[tr],reference['summary']['C'])
    ps = dict(zip(('head_both','head_AAL116sphere','head_Power264'),np.split(test,3)))
    err = float(np.max(np.abs(ps['head_both']-reference['prob'])))
    assert err < 1e-6 and roc_auc_score(y[te],ps['head_both']) == reference['summary']['AUC'], err
    traces = {'head_both': dict(C=reference['summary']['C'],iterations=steps,
                                fit=h.metrics(y[tr],train,.5), assessed=h.metrics(y[te],ps['head_both'],.5))}
    del blocks,values,dual
    for mode in ('raw','frozen'):
        for i,atlas in enumerate(ATLASES):
            x = raw[atlas] if mode == 'raw' else v[:,i].reshape(len(y),-1)
            tag = mode+'_'+atlas
            ps[tag], traces[tag] = single(x,y,ids,tr,te)
        ps[mode+'_both'] = (ps[mode+'_'+ATLASES[0]]+ps[mode+'_'+ATLASES[1]])/2
    old = h.read(JOB/'primary-diagnostic/ucla/raw_FC'/f'fold{fold}.private.json')
    assert old['people']==ids[te].tolist() and old['y']==y[te].tolist()
    raw_err=float(np.max(np.abs(ps['raw_Power264']-old['p'])))
    assert raw_err<1e-6 and roc_auc_score(y[te],ps['raw_Power264'])==old['summary']['AUC']
    return dict(fold=fold,ids=ids[te].tolist(),y=y[te].tolist(),p={k:z.tolist() for k,z in ps.items()},
                traces=traces,reference_error=err,raw_reference_error=raw_err)


def aggregate(records):
    rng=np.random.default_rng(11)
    scores, boot = {}, {}
    for row in records:
        y=np.array(row['y'])
        neg,pos=(np.flatnonzero(y==i) for i in (0,1))
        ns,ps=(rng.integers(len(z),size=(2000,len(z))) for z in (neg,pos))
        samples=np.column_stack((neg[ns],pos[ps]))
        nc,pc=(np.stack([(draw==i).sum(1) for i in range(draw.shape[1])],axis=1) for draw in (ns,ps))
        for tag,v in row['p'].items():
            p=np.array(v)
            scores.setdefault(tag,[]).append(metrics(y,p))
            boot.setdefault(tag,[]).append(resampled(y,p,samples,nc,pc))
    means={k:np.mean(v,axis=0) for k,v in scores.items()}
    paired={}
    pairs=[(mode+'_both',mode+'_'+a) for mode in ('head','frozen','raw') for a in ATLASES]
    pairs += [('frozen_'+a,'raw_'+a) for a in (*ATLASES,'both')]
    for a,b in pairs:
        delta=np.mean(np.array(boot[a])-boot[b],axis=0)
        paired[a+' minus '+b]={m:dict(delta=float(means[a][i]-means[b][i]),
                                      ci95=np.quantile(delta[:,i],[.025,.975]).tolist()) for i,m in enumerate(METRICS)}
    return dict(people=sum(len(r['ids']) for r in records),folds=len(records),seed=11,reps=2000,
                bank=BANK,checkpoint=primary.CHECKPOINT,manifest=primary.MANIFEST,
                source=h.digest(Path(__file__).read_bytes()), scores={k:dict(zip(METRICS,v)) for k,v in means.items()},
                paired=paired,max_reference_probability_error=max(r['reference_error'] for r in records),
                max_raw_probability_error=max(r['raw_reference_error'] for r in records))


def main(smoke):
    dest=ROOT/('smoke' if smoke else 'formal')
    dest.mkdir(exist_ok=True)
    lock=(dest/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    src=h.digest(Path(__file__).read_bytes())
    def status(state,**kw):
        h.write(dest/'status.json',dict(state=state,time=time.time(),pid=os.getpid(),**kw))
    status('checking_inputs')
    try:
        data=inputs()
        records=[]
        for fold in range(1 if smoke else 5):
            p=dest/f'fold{fold}.private.json'
            status('fitting',fold=fold,complete=len(records))
            if not p.exists():
                record=fold_readout(fold,data)
                h.write(p,dict(source=src,bank=BANK,**record))
            record=h.read(p)
            assert record['source']==src and record['bank']==BANK and record['ids']==data[0][data[2]==fold].tolist()
            records.append(record)
        result=aggregate(records)
        if not smoke:
            assert result['people']==171 and len(set(k for r in records for k in r['ids']))==171
        h.write(dest/'aggregate.json',result)
        status('complete',people=result['people'],folds=len(records))
    except Exception as exc:
        status('failed',reason=type(exc).__name__+': '+str(exc))
        raise


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    # Archived full-width and raw LR fits used two BLAS threads.
    with threadpool_limits(limits=2):
        main(parser.parse_args().smoke)
