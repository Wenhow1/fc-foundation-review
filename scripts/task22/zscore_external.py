"""CPU report-only external readout for Z5 in the registered standardized input space."""
import fcntl
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

from common116 import PRIMARY, atlas_fc, cohorts, external_scores, fit_external, mapped_banks, row_views
from external16.protocol import digest, read, write
from frozen_checkpoint import bind
from task22.registry import MODEL, OUT, Z5, status
from task22.zscore import on_input


def progress(state, **fields):
    write(OUT/'z5-external-progress.json',dict(state=state,**fields))


def run():
    while status(Z5)!='complete':
        if status(Z5)=='failed':
            progress('stopped_before_readout')
            return
        progress('waiting_for_e20')
        time.sleep(45)
    train,test,index,_ = cohorts()
    model,build,_,checkpoint,_ = bind(Z5)
    build=on_input(build)
    sha=digest(checkpoint)
    adhd=next(r for r in train['adhd'] if 'Power264' in row_views(r,index))
    _,_,xyz=atlas_fc(adhd,'Power264',index,set(),None)
    folder=D/'private'/'z5-external'
    folder.mkdir(parents=True,exist_ok=True)
    results={}
    def report(step,phase,task,**fields):
        progress(step,phase=phase,task=task,**fields)
    for endpoint in PRIMARY:
        summary=folder/f'{endpoint}.json'
        if not summary.is_file():
            head='adhd' if endpoint=='nyu' else endpoint
            dev,held=train[head],test[endpoint]
            ref=read(Q/'common116'/MODEL/f'external-{endpoint}.private.json')
            assert all(ref[k]==[p[field] for p in held] for k,field in (('keys','key'),('y','y'),('sites','site')))
            anchor=dict(ref,p=ref['p']['b'])
            train_banks,cov= mapped_banks(dev,index,model,build,folder,'dev',head,report,xyz,sha)
            ext_banks,held_cov=mapped_banks(held,index,model,build,folder,'external',endpoint,report,xyz,sha)
            probabilities,logs=fit_external(train_banks,ext_banks,dev,held,head,endpoint,report)
            evaluations,_=external_scores(probabilities,anchor,held)
            write(folder/f'{endpoint}.private.json',
                  dict(keys=ref['keys'],y=ref['y'],sites=ref['sites'],p=probabilities['b'].tolist(),
                       fit=logs,checkpoint=sha,threshold=.5))
            write(summary,dict(n=len(held),scores={m:v['b'] for m,v in evaluations.items()},
                               coverage=dict(development=cov,external=held_cov),checkpoint=sha))
            for path in folder.glob(f'external-{endpoint}-*.npy'):
                path.unlink()
        results[endpoint]=read(summary)
        assert results[endpoint]['checkpoint']==sha
        write(OUT/'z5-external.json',results)
    for path in folder.glob('dev-*.npy'):
        path.unlink()
    progress('complete')


if __name__=='__main__':
    os.umask(0o077)
    with (D/'zscore-external.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
        except Exception as exc:
            progress('failed',reason=type(exc).__name__)
            raise
