"""Start new fine-tuning tickets serially after FM14 and the new pretraining arms."""
import os,sys,subprocess,time,math,fcntl
from pathlib import Path
Q=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Q))
from task25.queue25 import admit,read
def terminal(tag):
    return any((Q/'jobs'/tag/name).exists() for name in ('train/done.json','task25-failure.json','failed.json'))
with (Q/'task25/ft-dispatch.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not all(terminal(t) for t in ('FM14-asd','D1-row25','Y0-noYale25','Y1-noYaleABCD25')):time.sleep(45)
    for task in ('ucla','adhd','asd'):
        d=Q/'jobs'/('FT25-'+task)
        while not (d/'smoke/restore-verified.json').exists():time.sleep(30)
        for mode in ('measure','train'):
            dest=d/mode
            marker=dest/('peak.json' if mode=='measure' else 'done.json')
            if marker.exists():continue
            gpu=8192 if mode=='measure' else math.ceil(read(d/'measure/peak.json')['peak_reserved']/2**20*1.25)+1536
            while not admit(gpu,8):time.sleep(30)
            with (d/f'{mode}.log').open('a') as log:
                p=subprocess.run(['bash',str(Q/'run.sh'),'task25/tuning.py',task,mode],
                                 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',V2_GPU_BUDGET_MIB=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8'),stdout=log,stderr=subprocess.STDOUT)
            if p.returncode or not marker.exists():
                (d/'failed.json').write_text(str(dict(mode=mode,code=p.returncode)))
                break
