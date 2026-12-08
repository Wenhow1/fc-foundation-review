"""Repeat accepted public-space H2 on the three missing encoder seeds."""
import sys,shutil,time,json,fcntl
from pathlib import Path
Q=Path(__file__).resolve().parents[1];sys.path.insert(0,str(Q))
import head1207_common as old
from external16.protocol import read,write,digest
from frozen_checkpoint import location
from functools import partial
old.torch.set_num_threads(1)
# Each fit is restartable at its private prediction and loss-curve receipt.
base_fold=old.fold_fit
def fold(*args,**kwargs):
    kwargs['checkpoints']=False
    return base_fold(*args,**kwargs)
old.fold_fit=fold
d=Q/'task25'
with (d/'heads.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for s in (12,13,14):
        tag=f'C3ns-s{s}-half'
        old.ROOT=d/'heads'/tag;old.SOURCE=Q/'common116'/tag;old.TAG=tag
        for task,n in old.TASKS.items():
            result=old.ROOT/'results'/f'{task}.json'
            if result.exists():continue
            while shutil.disk_usage(Q).free<12*2**30:time.sleep(60)
            ro=read(old.NATIVE/'private'/task/'ready.json')
            c=read(old.SOURCE/f'dev-{task}.private.json')
            ref=read(Q/'eval'/tag/f'{task}.private.json')
            assert ro['keys']==c['keys']==ref['keys'] and ro['fold']==c['fold']==ref['fold'] and ro['y']==c['y']==ref['y']
            sha=digest(location(tag));assert c['checkpoint']==sha
            ro['checkpoint']=sha;ref.update(p=c['p']['b'],history={a:c['fit'][a] for a in ro['atlas_order']})
            private=old.ROOT/'private'/task;private.mkdir(parents=True,exist_ok=True)
            for atlas in ro['atlas_order']:
                stamp=read(old.SOURCE/f'dev-{task}-{atlas}.private.json')
                assert stamp['checkpoint']==sha and stamp['keys']==[ro['keys'][i] for i in ro['views'][atlas]]
            h2=old.fit_h2(task,private,ro,ref)
            write(result,dict(seed=s,task=task,H1=old.task_metrics(ref,ref['p']).tolist(),H2=h2))
