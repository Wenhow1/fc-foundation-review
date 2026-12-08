"""Fixed-budget 2L vs 1L, paired separately within seeds 11 and 12."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

import numpy as np

from common116 import paired_draws, task_metrics, torch
from external16.protocol import digest, read, write
from frozen_checkpoint import bind, location
from task22.readout22 import score_folder, scored
from task22.reconstruction import rest_errors, rest_inputs
from task22.registry import ALLV, DEPTH_PAIRS, DEPTH_REPLICA, OUT, status

EPOCHS = (5,10,15,20)
TASKS = ('asd','adhd','ucla')
PRIVATE = D/'private'/'depth-pairs'


def point(tag, seed, epoch):
    final=location(tag)
    ckpath=final.with_name(f'epoch_{epoch:03d}.pt')
    checksum=digest(ckpath)
    local=PRIVATE/f'{tag}-E{epoch}.private.json'
    if local.is_file():
        r=read(local)
        assert r['sha']==checksum
        return r
    if epoch==20:
        eval_native(tag)
        vals=read(Q/'eval'/tag/'mse.private.json')['rest']
    else:
        previous=D/'private'/f'{tag}-E{epoch}-rest.json'
        if previous.is_file() and read(previous).get('sha')==checksum:
            vals=read(previous)['errors']
        else:
            model,build,end,_,_=bind(tag)
            ck=torch.load(ckpath,map_location='cpu',mmap=True,weights_only=False)
            assert ck['config']==end['config'] and ck['history']==end['history'][:epoch]
            assert ck['epoch']==epoch and ck['step']==epoch*233 and ck['config']['seed']==seed
            model.load_state_dict(ck['model'],strict=True)
            vals=rest_errors(model,build)[0].tolist()
    assert len(vals)==72 and np.isfinite(vals).all()
    r=dict(sha=checksum,rest=vals)
    write(local,r)
    return r


def progress(stem,state,**data):
    write(OUT/f'{stem}-progress.json',dict(state=state,**data))


def eval_native(tag):
    dest=Q/'eval'/tag
    if not (dest/'complete.json').is_file():
        subprocess.run(['bash',str(Q/'run.sh'),'evaluate.py',tag],check=True)


def public_prediction(tag,task,baseline):
    if baseline:
        r=read(Q/'common116'/tag/f'dev-{task}.private.json')
        return dict(keys=r['keys'],y=r['y'],fold=r['fold'],site=r['sites'],p=r['p']['b'])
    return read(score_folder(tag,False)/f'{task}.private.json')


def compare(tag,anchor,seed,stem):
    cks=[bind(t)[2] for t in (tag,anchor)]
    assert all(c['epoch']==20 and c['step']==4660 and c['config']['seed']==seed for c in cks)
    den=rest_inputs()[3]
    assert den.shape==(72,)
    draws=np.random.default_rng(11).integers(0,72,(2000,72))
    curve={}
    for epoch in EPOCHS:
        progress(stem,'rest2',epoch=epoch)
        a,b=(point(t,seed,epoch) for t in (tag,anchor))
        x,y=(np.asarray(r['rest']) for r in (a,b))
        diff=100*(y-x)
        values=np.quantile(diff[draws].mean(1)/den[draws].mean(1),(.025,.975)).tolist()
        curve[str(epoch)]=dict(steps=epoch*233,rest=[float(100*(1-e.mean()/den.mean())) for e in (x,y)],
                               delta=float(diff.mean()/den.mean()),ci95=values,
                               train_val_mse=[c['history'][epoch-1]['val_recon'] for c in cks],
                               sha=[a['sha'],b['sha']])
        write(OUT/f'{stem}-curve.json',curve)
    progress(stem,'public_H1')
    if tag in (DEPTH_REPLICA,ALLV):
        scored(tag)
    else:
        # The existing Task 22 readout already owns these files and its original gate.
        folder=score_folder(tag,False)
        while not all((folder/f'{t}.private.json').is_file() for t in TASKS):
            if (OUT/f'{tag}-error.json').is_file():
                raise RuntimeError('existing public H1 job needs attention')
            time.sleep(60)
    aa,bb=(np.asarray(read(Q/'eval'/t/'mse.private.json')['mse']) for t in (tag,anchor))
    assert aa.shape==bb.shape==(191,) and (np.isfinite(aa)&np.isfinite(bb)).all()
    va,vb=(read(Q/'eval'/t/'mse.private.json')['keys'] for t in (tag,anchor))
    assert va==vb and len(set(va))==191
    draw=np.random.default_rng(11).integers(0,191,(2000,191))
    diff=aa-bb
    result=dict(models=[tag,anchor],seed=seed,mse=dict(value=[float(v.mean()) for v in (aa,bb)],
                delta=float(diff.mean()),ci95=np.quantile(diff[draw].mean(1),(.025,.975)).tolist()),scores={})
    for scope in ('public','native'):
        result['scores'][scope]={}
        for t in TASKS:
            if scope=='native':
                a,b=(read(Q/'eval'/m/f'{t}.private.json') for m in (tag,anchor))
            else:
                a,b=public_prediction(tag,t,False),public_prediction(anchor,t,True)
            assert a['keys']==b['keys'] and len(set(a['keys']))==len(a['keys'])
            assert all(a[k]==b[k] for k in ('y','site','fold'))
            values=[task_metrics(r,r['p']) for r in (a,b)]
            result['scores'][scope][t]=dict(n=len(a['keys']),metrics=[v.tolist() for v in values],
                delta=(values[0]-values[1]).tolist(),ci95=np.quantile(paired_draws(a,b),(.025,.975),axis=0).T.tolist())
    write(OUT/f'{stem}.json',result)
    progress(stem,'complete')


def report_stem(tag,seed):
    return 'allviews20' if tag==ALLV else f'depth-pair-s{seed}'


def main(tag):
    os.umask(0o077)
    anchor=DEPTH_PAIRS[tag]
    seed=12 if tag.endswith('s12') else 11
    stem=report_stem(tag,seed)
    with (D/f'{stem}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT/f'{stem}.json').is_file():
            return
        progress(stem,'waiting_for_E20')
        # Reuse the independent one-layer curves as soon as the paired job waits.
        for epoch in EPOCHS:
            point(anchor,seed,epoch)
        while status(tag)!='complete':
            school=OUT/'depth-s12-school.json'
            stopped=(tag==DEPTH_REPLICA and school.is_file() and
                     read(school)['state'] in ('upstream_stopped','failed','protected'))
            if stopped or status(tag)=='failed':
                progress(stem,'training_stopped')
                return
            time.sleep(60)
        compare(tag,anchor,seed,stem)


if __name__=='__main__':
    try:
        main(sys.argv[1])
    except Exception as err:
        seed=12 if sys.argv[1].endswith('s12') else 11
        progress(report_stem(sys.argv[1],seed),'readout_error',error=type(err).__name__)
        raise
