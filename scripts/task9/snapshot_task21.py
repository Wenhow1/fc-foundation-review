"""Read aggregate-only Task 21 status and verified first-seed outcomes."""
import hashlib
import json
from pathlib import Path
from statistics import median

from task21 import JOBS, ABLATIONS, SUP

D = Path(__file__).resolve().parent


def snapshot(cutoff):
    def read(path):
        return json.loads(path.read_bytes()) if path.is_file() and path.stat().st_mtime<=cutoff else {}

    queue=read(D/'queue.json').get('active',{})
    gpu={}
    for tag in JOBS:
        job=D/'jobs'/tag
        train=job/'train'
        receipt=read(job/'smoke/restore-verified.json')
        train_done=train/'done.json'
        done=read(train_done)
        progress=read(train/'progress.json')
        peak=read(job/'measure/peak.json')
        error=read(job/'failed.json') or read(train/'status.json') or read(D/'eval'/tag/'task11-cpu-failed.json')
        summary=D/'eval'/tag/'task21-summary.json'
        supervised={t:train/f'{t}.json' for t in ('adhd','ucla')}
        result=(read(summary) if tag in ABLATIONS else
                {t:r for t,p in supervised.items() if (r:=read(p))})
        running=queue.get(tag,[None,None,None])
        state=('failed' if error else 'complete' if done and result else 'readout' if done else
               'training' if progress or running[1]=='train' else 'gpu_gate' if receipt else 'cpu_gate')
        row=dict(state=state,cpu=receipt,peak_mib=round(peak.get('peak_reserved',0)/2**20),
                 progress={k:v for k,v in progress.items() if k in ('epoch','updates','task','fold','part')},
                 error={k:v for k,v in error.items() if k in ('mode','code','script','epoch')},
                 reserved_mib=running[2],result=result)
        if done:
            row['training_completed_at']=int(train_done.stat().st_mtime)
        if tag in ABLATIONS:
            if result:
                row['readout_completed_at']=int(summary.stat().st_mtime)
            history=read(train/'metrics.json')
            row['saved']=len(history)
            if state=='training' and history:
                row['eta']=int((train/'metrics.json').stat().st_mtime
                               +(20-len(history))*median(r['seconds'] for r in history[-3:]))
            elif state=='training' and progress.get('people_in_epoch',0)>=400:
                rate=progress['seconds_in_epoch']/progress['people_in_epoch']
                row['eta']=int(progress['time']+rate*(20*progress['people_total']-progress['people_in_epoch']))
        else:
            row['cohorts_completed_at']={t:int(supervised[t].stat().st_mtime) for t in result}
            outer=[p for p in train.glob('*/*/outer.json') if p.stat().st_mtime<=cutoff]
            row['folds_done']=len(outer)
            if state=='training' and outer:
                start=(train/'first-lr.json').stat().st_mtime
                last=max(p.stat().st_mtime for p in outer)
                row['eta']=int(start+10*(last-start)/len(outer))
            elif state=='training' and (train/'first-lr.json').is_file():
                first_rounds=read(train/'adhd/fold0/inner-0.0001/metrics.json')
                if first_rounds:
                    # Three inner candidates and one refit per outer fold, six epochs
                    # per fit at most. Scale UCLA by cohort size and allow validation.
                    seconds=median(r['seconds'] for r in first_rounds)*1.2
                    start=(train/'first-lr.json').stat().st_mtime
                    row['eta']=int(start+5*4*6*(1+171/277)*seconds)
        gpu[tag]=row
    root=D/'task21'
    cpu={}
    for lane in ('H3','C2','C3'):
        status=read(root/(lane+'-status.json'))
        outputs={t:r for t in ('asd','adhd','ucla') if (r:=read(root/f'{lane}-{t}.json'))}
        x=dict(status=status,results=outputs)
        if status.get('state')=='fitting' and outputs:
            start=(root/(lane+'.pid')).stat().st_mtime
            last=max((root/f'{lane}-{t}.json').stat().st_mtime for t in outputs)
            x['eta']=int(start+3*(last-start)/len(outputs))
        elif lane=='H3' and status.get('state')=='fitting':
            folds=list((root/'H3-fits').glob('*/*/fold*/fold.private.json'))
            if folds:
                start=(root/'H3.pid').stat().st_mtime
                last=max(p.stat().st_mtime for p in folds)
                x['eta']=int(start+20*(last-start)/len(folds))
        cpu[lane]=x
    graphics={}
    for task in cpu['C3']['results']:
        path=root/f'C3-{task}.png'
        if path.is_file():
            graphics[task]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(gpu=gpu,cpu=cpu,graphics=graphics)
