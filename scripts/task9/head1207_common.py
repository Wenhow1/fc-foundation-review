"""Fit the original Task 21 heads on cached rule-b AAL116 development features."""
import argparse
import fcntl
from functools import partial
import os
from pathlib import Path
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from head1207_features import D, ROOT as NATIVE, TAG, TASKS, f, h
from head1207_fit import export_curves, fit, fold_fit
from native import fit as native_lr
from seed12_metrics import task_metrics
from task21_cpu import TopK, comparison, topk

ROOT = D/'head1207-common116'
SOURCE = D/'common116'/TAG
THREADS = 4
SHAPE = (116,1024)


def report(head, state, **fields):
    h.write(ROOT/'status.json',dict(head=head,state=state,time=time.time(),**fields))


def inputs(task):
    n = TASKS[task]
    ready = NATIVE/'private'/task/'ready.json'
    roster = h.read(ready)
    native = D/'eval'/TAG/f'{task}.private.json'
    assert f.digest(native)==roster['prediction_sha']
    native_score = h.read(native)
    common_path = SOURCE/f'dev-{task}.private.json'
    common = h.read(common_path)
    accepted = h.read(SOURCE/f'dev-{task}.json')
    assert len(roster['keys'])==n and len(set(roster['keys']))==n
    assert all(roster[k]==native_score[k]==common[k] for k in ('keys','fold','y'))
    assert roster['site']==native_score['site']==common['sites']
    assert set(roster['fold'])==set(range(5))
    assert roster['checkpoint']==common['checkpoint']==accepted['checkpoint']
    if task=='adhd':
        assert set(roster['site'])=={'PKU','KKI'}
    ref = {**native_score,'p':common['p']['b'],
           'history':{a:common['fit'][a] for a in roster['atlas_order']}}
    np.testing.assert_allclose(task_metrics(ref,ref['p']), accepted['output']['dev']['b']['metrics'],
                               rtol=0,atol=1e-12)

    private = ROOT/'private'/task
    private.mkdir(parents=True,exist_ok=True)
    binding = dict(checkpoint=roster['checkpoint'],roster_sha=f.digest(ready),
                   public_h1_sha=f.digest(common_path),atlas_manifests={})
    for atlas in roster['atlas_order']:
        src = SOURCE/f'dev-{task}-{atlas}.npy'
        meta = src.with_suffix('.private.json')
        stamp = h.read(meta)
        idx = np.asarray(roster['views'][atlas])
        assert stamp['keys']==[roster['keys'][i] for i in idx] and stamp['checkpoint']==roster['checkpoint']
        bank = np.load(src,mmap_mode='r',allow_pickle=False)
        assert bank.shape==(len(idx),*SHAPE) and bank.dtype==np.float64
        binding['atlas_manifests'][atlas] = f.digest(meta)
    receipt = private/'binding.json'
    if receipt.is_file():
        assert binding==h.read(receipt)
    else:
        assert not list(private.glob('*.npy'))
        h.write(receipt,binding)
    return private,roster,ref,accepted


def float_bank(task, atlas, private):
    src = SOURCE/f'dev-{task}-{atlas}.npy'
    target = private/f'{atlas}.npy'
    if not target.is_file():
        source = np.load(src,mmap_mode='r',allow_pickle=False)
        tmp = target.with_suffix('.partial')
        features = np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=source.shape)
        for start in range(0,len(source),32):
            sample=source[start:start+32]
            assert np.isfinite(sample).all()
            features[start:start+32] = sample
        features.flush()
        del features
        tmp.replace(target)
    return np.load(target,mmap_mode='r',allow_pickle=False)


def fit_h1(task, private, roster, ref, accepted):
    y,site,fold,keys=(np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    refit=np.full(len(y),np.nan)
    histories={}
    with threadpool_limits(limits=1):
        for atlas in roster['atlas_order']:
            report('H1','fitting',task=task,atlas=atlas)
            ix=np.asarray(roster['views'][atlas])
            x=np.load(SOURCE/f'dev-{task}-{atlas}.npy',mmap_mode='r',allow_pickle=False).reshape(len(ix),-1)
            gram=np.zeros((len(y),len(y)))
            gram[np.ix_(ix,ix)]=x@x.T
            p,_,histories[atlas]=native_lr(gram,y,site,fold,keys,keys,np.isin(np.arange(len(y)),ix))
            take=~np.isfinite(refit)&np.isfinite(p)
            refit[take]=p[take]
    assert np.isfinite(refit).all()
    score=task_metrics(ref,refit)
    official=accepted['output']['dev']['b']['metrics']
    np.testing.assert_allclose(score,official,rtol=0,atol=1e-12)
    maximum=float(np.max(np.abs(refit-np.asarray(ref['p']))))
    np.testing.assert_allclose(refit,ref['p'],rtol=0,atol=1e-8)
    h.write(private/'H1.private.json',dict({k:ref[k] for k in ('keys','y','site','fold')},
            p=refit.tolist(),checkpoint=accepted['checkpoint'],model=TAG,readout='AAL116-rule-b',
            head='H1',fit=histories))
    return dict(metrics=score.tolist(),max_h1_replay_error=maximum)


def fit_h2(task, private, roster, ref):
    reports=partial(report,'H2')
    fits=ROOT/'H2-fits'
    oof=np.full(TASKS[task],np.nan)
    choices=[]
    for atlas in roster['atlas_order']:
        bank = float_bank(task,atlas,private)
        for fold in range(5):
            result = fold_fit(task,atlas,fold,bank,roster,False,dict(mode='full'),
                              fits_root=fits,report=reports,checkpoints=True)
            ix = np.asarray(result['indices'])
            take = ~np.isfinite(oof[ix])
            oof[ix[take]] = np.asarray(result['h2'])[take]
            choices.append({k:result[k] for k in ('dropout','epochs')})
    assert np.isfinite(oof).all()
    h.write(private/'H2.private.json',dict({k:ref[k] for k in ('keys','y','site','fold')},
            p=oof.tolist(),checkpoint=roster['checkpoint'],model=TAG,readout='AAL116-rule-b',head='H2'))
    rows = export_curves(task,roster['atlas_order'],ref,fits_root=fits,output_root=ROOT)
    return dict(**comparison(oof,ref),choices=choices,curve_rows=rows)


def fit_h3(task, private, roster, ref):
    for atlas in roster['atlas_order']:
        float_bank(task,atlas,private)
    result=topk(task,private,roster,ref,output_root=ROOT,report=report,checkpoints=True)
    path=ROOT/'private'/f'{task}-H3.private.json'
    payload=h.read(path)
    h.write(path,dict(payload,checkpoint=roster['checkpoint'],model=TAG,readout='AAL116-rule-b',head='H3'))
    return result


def smoke():
    private,roster,_,_=inputs('asd')
    atlas=roster['atlas_order'][0]
    idx=np.asarray(roster['views'][atlas])
    y,fold,site,keys=(np.asarray(roster[k])[idx] for k in ('y','fold','site','keys'))
    bank=float_bank('asd',atlas,private).reshape(len(idx),-1)
    outer=np.flatnonzero(fold!=0)
    a,b=h.inner_partition(outer,y,keys)[0]
    small=lambda ix: np.concatenate([ix[y[ix]==v][:4] for v in (0,1)])
    train,valid=small(a),small(b)
    receipt={}
    for tag,value,factory in (('H2',.2,None),('H3',16,TopK)):
        dest=ROOT/'smoke'/tag
        if not (dest/'last.pt').is_file():
            fit(bank,y,site,train,valid,value,11,dest,epochs=2,factory=factory,
                checkpoints=True,stop_after=1)
        before=torch.load(dest/'last.pt',map_location='cpu',weights_only=False)
        assert len(before['history']) in (1,2) and before['optimizer']['state']
        if len(before['history'])==1:
            assert before['best_epoch']==1
        result=fit(bank,y,site,train,valid,value,11,dest,epochs=2,factory=factory,checkpoints=True)
        saved=torch.load(dest/'last.pt',map_location='cpu',weights_only=False)
        best=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
        final=torch.load(dest/'epoch_002.pt',map_location='cpu',weights_only=True)
        assert [row['epoch'] for row in saved['history']]==[1,2]
        assert best['epoch']==result['best_epoch'] and final['epoch']==2
        assert np.isfinite(result['val_loss'])
        assert np.isfinite(result['predictions']).all() and np.std(result['predictions'])>0
        steps=next(iter(saved['optimizer']['state'].values()))['step'].item()
        assert steps==2
        receipt[tag]=dict(epochs=2,best=best['epoch'],optimizer_steps=int(steps),n_train=len(train),
                          n_validation=len(valid))
    h.write(ROOT/'smoke.json',receipt)


def run():
    assert set(h.read(ROOT/'smoke.json'))=={'H2','H3'}
    for task,n in TASKS.items():
        report(None,'checking',task=task)
        private,roster,ref,accepted=inputs(task)
        for head,fn in (('H1',partial(fit_h1,accepted=accepted)),('H2',fit_h2),('H3',fit_h3)):
            target=ROOT/'results'/f'{task}-{head}.json'
            if target.is_file():
                continue
            result=fn(task,private,roster,ref)
            h.write(target,dict(result,model=TAG,checkpoint=roster['checkpoint'],n=n,
                                head=head,completed_at=int(time.time())))
    report(None,'complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(THREADS)
    with (ROOT/'run.lock').open('a') as lock, threadpool_limits(limits=THREADS):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if args.smoke:
                report(None,'smoke',task='asd')
                smoke()
            else:
                run()
        except Exception as exc:
            p=ROOT/'status.json'
            last=h.read(p) if p.is_file() else {}
            report(last.get('head'),'failed',task=last.get('task'),error=type(exc).__name__)
            raise
