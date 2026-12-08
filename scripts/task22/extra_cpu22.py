"""Task 22 extras using only signed saved probabilities and checkpoints."""
import fcntl
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D=Path(__file__).resolve().parent
Q=D.parent
sys.path.insert(0,str(Q))

import numpy as np

from external16.protocol import PRIMARY, TASKS as EXTERNAL, TRAIN_COUNTS, digest, read, write
from frozen_checkpoint import bind, torch
from task22.reconstruction import rest_errors,rest_inputs
from task22.registry import MODEL, OUT

SEEDS=(11,12,13,14)
REPLICATES=2000
STEPS_PER_CLEAN_EPOCH=233
LONG='C3ns-long-half'
PRIVATE=D/'private'/'extra-cpu'


def aligned(path, reference, field=None, external=False):
    r=read(path)
    expected=reference['keys']
    bykey={k:i for i,k in enumerate(r['keys'])}
    assert len(bykey)==len(r['keys'])==len(expected) and set(bykey)==set(expected)
    order=np.array([bykey[k] for k in expected])
    for name,alias in (('y','y'),('site','sites'),('fold','fold')):
        if name=='fold' and external:
            continue
        got=r.get(name,r.get(alias))
        want=reference.get(name,reference.get(alias))
        np.testing.assert_array_equal(np.asarray(got)[order],want)
    result=np.asarray(r['p'] if field is None else r['p'][field])[order]
    assert np.isfinite(result).all() and ((0<=result)&(result<=1)).all()
    return result


def score(y, p):
    return .5*(p[...,y==1].mean(-1)+p[...,y==0].mean(-1))


def development_ba(correct, ref):
    y,fold,site=(np.asarray(ref[k]) for k in ('y','fold','site'))
    rng=np.random.default_rng(11)
    point=np.zeros((len(correct),5))
    boot=np.zeros((REPLICATES,len(correct),5))
    for k in range(5):
        use=fold==k
        point[:,k]=score(y[use],correct[:,use])
        for label in (0,1):
            total=(use & (y==label)).sum()
            assert total>0
            for name in np.unique(site[use]):
                pool=np.flatnonzero(use & (site==name) & (y==label))
                if len(pool):
                    draws=rng.choice(pool,(REPLICATES,len(pool)),replace=True)
                    boot[:,:,k]+=correct[:,draws].sum(-1).T/(2*total)
    return point.mean(1),boot.mean(2)


def external_ba(correct, ref):
    y=np.asarray(ref['y'])
    pos=y==1
    rng=np.random.default_rng(11)
    draws=rng.integers(0,len(y),(REPLICATES,len(y)))
    classes=pos[draws]
    valid=classes.any(1)&(~classes).any(1)
    draws,classes=draws[valid],classes[valid]
    sampled=correct[:,draws]
    a=(sampled*classes).sum(-1)/classes.sum(-1)
    b=(sampled*~classes).sum(-1)/(~classes).sum(-1)
    return score(y,correct), .5*(a+b).T


def compare_ba(scope,task):
    outside=scope=='external'
    raw=Q/'external16'/'scores'/'Pearson'/f'{task}.private.json' if outside else Q/'task14-r'/'scores'/'B11'/f'{task}.private.json'
    ref=read(raw)
    n=EXTERNAL[task][1] if outside else TRAIN_COUNTS[task]
    assert len(set(ref['keys']))==len(ref['keys'])==n
    models={}
    public=[]
    native=[]
    for s in SEEDS:
        tag=f'C3ns-s{s}-half'
        pub=Q/'common116'/tag/f'{scope}-{task}.private.json'
        root=Q/'external16'/'scores' if outside else Q/'eval'
        direct=root/tag/f'{task}.private.json'
        public.append('public-'+str(s))
        native.append('native-'+str(s))
        models[public[-1]]=aligned(pub,ref,'b',outside)
        models[native[-1]]=aligned(direct,ref,external=outside)
    if not outside:
        random=D/'private'/'representations'/f'{task}-oof.json'
        models['random']=aligned(random,ref,'random/output')
    bank={'Pearson':aligned(raw,ref,None if outside else 'raw',outside),**models}
    names=list(bank)
    correct=(np.stack(list(bank.values()))>=.5)==np.asarray(ref['y'])
    values,draws=(external_ba if outside else development_ba)(correct,ref)
    delta=values-values[0]
    diff=draws-draws[:,[0]]
    def item(indices):
        return dict(ba=float(values[indices].mean()),delta=float(delta[indices].mean()),
                    ci95=np.quantile(diff[:,indices].mean(1),(.025,.975)).tolist())
    unpack={name:item([i]) for i,name in enumerate(names) if name!='Pearson'}
    unpack['public']=item([names.index(k) for k in public])
    unpack['native']=item([names.index(k) for k in native])
    return dict(scope=scope,task=task,n=n,pearson_ba=float(values[0]),resamples=len(draws),runs=unpack)


def ba():
    p=OUT/'ba-paired22.json'
    rows=[compare_ba(scope,t) for scope,tasks in (('dev',TRAIN_COUNTS),('external',PRIMARY)) for t in tasks]
    write(p,dict(state='complete',rows=rows))


def source_checkpoint(tag):
    model,build,ck,path,_=bind(tag)
    assert ck['config']['seed']==11 and ck['epoch']==20
    assert ck['step']==(16020 if tag==LONG else 4660)
    return model,build,ck,path


def checkpoint_point(tag, model,build,final,final_path,row,den):
    epoch,step=row['epoch'],row['updates']
    path=final_path.with_name(f'epoch_{epoch:03}.pt')
    if not path.is_file():
        return None
    sha=digest(path)
    saved=PRIVATE/f'{tag}-E{epoch}.private.json'
    if saved.is_file():
        vals=read(saved)
        assert vals['sha']==sha
        errors=np.array(vals['errors'])
    elif epoch==20:
        source=Q/'eval'/tag
        receipt=read(source/'complete.json')
        assert receipt['sha']==sha and receipt['seed']==11
        errors=np.asarray(read(source/'mse.private.json')['rest'])
    else:
        reference=D/'private'/f'{tag}-E{epoch}-rest.json'
        if reference.is_file() and read(reference).get('sha')==sha:
            errors=np.asarray(read(reference)['errors'])
        else:
            stored=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
            assert stored['epoch']==epoch and stored['step']==step
            assert stored['config']==final['config'] and stored['history']==final['history'][:epoch]
            model.load_state_dict(stored['model'],strict=True)
            errors,observed=rest_errors(model,build)
            np.testing.assert_array_equal(observed,den)
    assert errors.shape==den.shape==(72,) and np.isfinite(errors).all()
    if not saved.is_file():
        write(saved,dict(sha=sha,errors=errors.tolist()))
    rest=100*(1-errors.mean()/den.mean())
    if epoch==20:
        np.testing.assert_allclose(rest,read(Q/'eval'/tag/'reconstruction.json')['rest'],rtol=0,atol=1e-10)
    return dict(block=epoch,steps=step,equivalent_epoch=step/STEPS_PER_CLEAN_EPOCH,rest=float(rest),sha=sha)


def long_curve():
    out=OUT/'long-clean-curve22.json'
    state=dict(state='running',rows={},missing_exact_steps=[],people=72)
    den=rest_inputs()[3]
    for t in (MODEL,LONG):
        model,build,end,path=source_checkpoint(t)
        state['rows'][t]=[]
        if t==LONG:
            saved={r['updates'] for r in end['history']
                   if path.with_name(f"epoch_{r['epoch']:03}.pt").is_file()}
            exact=[STEPS_PER_CLEAN_EPOCH*e for e in range(5,66,5)]
            state['missing_exact_steps']=[i for i in exact if i not in saved]
        # Use the already accepted endpoint and the latest available intermediate first.
        for row in reversed(end['history']):
            epoch=row['epoch']
            if t==MODEL and epoch not in (5,10,15,20):
                continue
            if not path.with_name(f'epoch_{epoch:03}.pt').is_file():
                continue
            write(OUT/'long-clean-curve22-progress.json',dict(state='scoring',model=t,block=epoch))
            v=checkpoint_point(t,model,build,end,path,row,den)
            state['rows'][t].append(v)
            state['rows'][t].sort(key=lambda r:r['steps'])
            write(out,state)
        del model,end
    # Tail comparison uses the same 72-person draw for numerator and denominator.
    a,b=(np.asarray(read(PRIVATE/f'{LONG}-E{epoch}.private.json')['errors']) for epoch in (15,20))
    draws=np.random.default_rng(11).integers(0,72,(REPLICATES,72))
    improvement=100*(a-b)
    state['tail']=dict(delta=float(improvement.mean()/den.mean()),
             ci95=np.quantile(improvement[draws].mean(1)/den[draws].mean(1),(.025,.975)).tolist())
    state['state']='complete'
    write(out,state)
    write(OUT/'long-clean-curve22-progress.json',dict(state='complete'))


if __name__=='__main__':
    os.umask(0o077)
    choice=sys.argv[1]
    assert choice in ('ba','curve')
    with (D/f'extra-cpu22-{choice}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            (ba if choice=='ba' else long_curve)()
        except Exception as exc:
            if choice=='curve':
                write(OUT/'long-clean-curve22-progress.json',dict(state='failed',error=type(exc).__name__))
            raise
