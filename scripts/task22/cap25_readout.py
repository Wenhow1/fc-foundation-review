"""Read and pair both Task 22 sampling arms after their final checkpoints."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))

import numpy as np
from common116 import paired_draws, task_metrics
from external16.protocol import digest, read, write
from frozen_checkpoint import location
from task22.readout22 import TASKS, compare
from task22.registry import CAP25, MODEL, OUT, Q, job, spec, status


def native_pairs(tag, task, refs):
    def stored(model):
        folder=Q/'eval'/model
        assert (folder/'complete.json').is_file()
        return read(folder/f'{task}.private.json')
    a=stored(tag)
    assert len(a['keys'])==len(set(a['keys']))
    score=task_metrics(a,a['p'])
    result={}
    for ref in refs:
        b=stored(ref)
        assert all(a[k]==b[k] for k in ('keys','fold','site','y'))
        baseline=task_metrics(b,b['p'])
        result[ref]=dict(n=len(a['keys']),metrics=score.tolist(),reference=baseline.tolist(),
                         delta=(score-baseline).tolist(),
                         ci=np.quantile(paired_draws(a,b),(.025,.975),axis=0).T.tolist())
    return result


def score(tag):
    marker=OUT/f'{tag}-progress.json'
    write(marker,dict(state='native',model=tag))
    dest=Q/'eval'/tag
    if not (dest/'complete.json').is_file():
        subprocess.run(['bash',str(Q/'run.sh'),'evaluate.py',tag],check=True)
    refs=(MODEL,'J5-eq-half')
    vals=[read(Q/'eval'/t/'mse.private.json') for t in (tag,*refs)]
    assert len(vals[0]['keys'])==len(set(vals[0]['keys']))==191
    assert all(a['keys']==vals[0]['keys'] for a in vals)
    result=compare(tag,publish=False,
                   notify=lambda state,**kw:write(marker,dict(state=state,**kw)))
    result['native']={ref:{} for ref in refs}
    for task in TASKS:
        for ref,pairing in native_pairs(tag,task,refs).items():
            assert pairing['n']==result['anchors'][ref]['tasks'][task]['n']
            result['native'][ref][task]=pairing
    schedule=read(job(tag)/'train'/'schedule.json')
    audited=read(OUT/'cap25-schedule-audit.json')[tag]
    cfg=spec(tag)
    exposures=schedule['exposures']
    assert schedule['updates']==cfg['total'] and exposures['ABCD']==cfg['total']*4
    assert sum(exposures.values())==cfg['total']*16
    assert schedule['fingerprint']==audited['fingerprint']
    result.update(checkpoint_sha256=digest(location(tag)),schedule=schedule)
    write(OUT/f'{tag}-gate.json',result)
    write(marker,dict(state='complete',model=tag))


def main():
    os.umask(0o077)
    with (D/'cap25-readout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending=list(CAP25)
        while pending:
            for tag in pending[:]:
                if (OUT/f'{tag}-gate.json').is_file() or status(tag)=='failed':
                    pending.remove(tag)
                elif status(tag)=='complete':
                    try:
                        score(tag)
                    except Exception as err:
                        traceback.print_exc()
                        write(OUT/f'{tag}-error.json',dict(reason=type(err).__name__))
                    pending.remove(tag)
            if pending:
                time.sleep(45)


if __name__=='__main__':
    main()
