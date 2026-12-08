"""CPU preflight and signed intermediate REST2 readouts for §11."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

from external16.protocol import write
from frozen_checkpoint import V2, inputs, torch
from task22.continue22 import file_sha
from task22.reconstruction import rest_errors
from task22.registry import CONTINUATIONS, OUT, job, read, status, verdict


def need_preflight(tag):
    if (job(tag)/'smoke/restore-verified.json').exists() or (job(tag)/'failed.json').exists():
        return False
    if tag=='C2-continue-half':
        return True
    parent = verdict('2L-half')
    return status('2L-half')=='complete' and parent.get('complete') and parent['rest']<25.


def curve(tag):
    folder = job(tag)/'train'
    destination = OUT/f'{tag}-curve.json'
    published = read(destination)
    points = published.get('points',[])
    present = {r['epoch'] for r in points}
    for epoch in (25,30,35,40):
        path = folder/f'epoch_{epoch:03}.pt'
        if epoch in present or not path.is_file():
            continue
        ck = torch.load(path,map_location='cpu',mmap=True,weights_only=False)
        assert ck['epoch']==epoch and ck['step']==233*epoch and ck['config']['task11']==tag
        assert ck['history'][-1]['epoch']==epoch
        if epoch==40:
            endpoint=verdict(tag)
            if not endpoint.get('complete'):
                continue
            score=endpoint['rest']
        else:
            write(OUT/'continuation-progress.json',dict(state='reading_rest2',job=tag,epoch=epoch))
            model = V2('noSim')
            model.load_state_dict(ck['model'])
            model.eval().requires_grad_(False)
            errors,denominator = rest_errors(model,inputs)
            score = 100*(1-errors.mean()/denominator.mean())
        points.append(dict(epoch=epoch,updates=ck['step'],mse=ck['history'][-1]['val_recon'],
                           rest=float(score),sha=file_sha(path)))
        write(destination,dict(points=points,parent=ck['config']['continuation']))


def main():
    os.umask(0o077)
    with (D/'continuation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for tag in CONTINUATIONS:
                if need_preflight(tag):
                    write(OUT/'continuation-progress.json',dict(state='cpu_preflight',job=tag))
                    subprocess.run(['bash',str(Q/'run.sh'),'task22/preflight22.py',tag],check=True)
                try:
                    curve(tag)
                except Exception as exc:
                    traceback.print_exc()
                    write(OUT/'continuation-progress.json',dict(state='readout_failed',job=tag,reason=type(exc).__name__))
                    continue
            results = [verdict(t) for t in CONTINUATIONS]
            half = verdict('2L-half')
            skip_half = status('2L-half')=='failed' or half.get('complete') and half['rest']>=25.
            c2_done = status('C2-continue-half')=='failed' or results[0].get('complete')
            half_done = skip_half or status('2L-half-continue')=='failed' or results[1].get('complete')
            if c2_done and half_done:
                write(OUT/'continuation-progress.json',dict(state='complete',half_skipped=bool(skip_half)))
                return
            if read(OUT/'continuation-progress.json').get('state')!='readout_failed':
                write(OUT/'continuation-progress.json',dict(state='waiting'))
            time.sleep(45)


if __name__=='__main__':
    main()
