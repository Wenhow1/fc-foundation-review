"""Whitelist Task 22 aggregate-only receipts for the rolling meeting package."""
from pathlib import Path

from .fm14.registry import JOBS as FM_JOBS
from .registry import ALLV, CAP25, CONTINUATIONS, G, JOBS, LR_RATES, MODEL, OUT, Q, STANDARDIZED, job, read, status, terminal_epoch

GROUPS = (
    'abcd-fisher','evaluation-fc','training-fc','fc-progress','node-mask','mask-progress',
    'depth-decision','depth-progress','smooth-progress','heads-progress','readout-progress',
    'split-progress','finetune-smoke','continuation-progress','heads10-smoke',
    'fm14-inventory','fm14-gfm-checkpoint','fm14-gfm-adapter-smoke',
    *(f'threshold15-{t}' for t in ('asd','adhd','ucla','external','external-progress')),
    *(f'fm14-{task}-{arm}' for task in ('asd','adhd','ucla')
      for arm in ('progress','paired','gfm-frozen','gfm-prompt')),
    'zscore-progress','zscore-reference','zscore-audit','z5-external','z5-external-progress',
    'depth-s12-school','depth-lr-school','ba-paired22','long-clean-curve22','long-clean-curve22-progress',
    *(f'depth-pair-s{s}{part}' for s in (11,12) for part in ('','-progress','-curve')),
    *(f'{tag}-curve' for tag in CONTINUATIONS),
    *(f'{t}-heads10' for t in ('asd','adhd','ucla')),
    *(f'{x}-depth' for x in ('D1024-2L','D1024-1L','C2','C3ns-s11-half')),
    *(f'{x}-smooth' for x in ('D1024-2L','C2','C3ns-s11-half')),
    *(f'{task}-{part}' for task in ('asd','adhd','ucla')
      for part in ('overfit','split','labels','labels-progress','PCA64','228','max','mean')),
    *(f'{tag}-{part}' for tag in JOBS for part in ('gate','error')),
    'cap25-schedule-audit', *(f'{tag}-progress' for tag in CAP25),
    'multiview19-progress','multiview19-dev','multiview19-external','multiview19-audit',
    'allviews20','allviews20-curve','allviews20-progress','allviews20-sampling','allviews20-order',
    'simsiam-cross20','simsiam-cross20.partial','simsiam-cross20-progress',
)


def snapshot(cutoff):
    def accepted(p):
        return p.is_file() and p.stat().st_mtime<=cutoff
    data = {k:read(OUT/f'{k}.json') for k in GROUPS if accepted(OUT/f'{k}.json')}
    root24 = Q/'task24/results'
    if accepted(root24/'queue.json'):
        data['task24-fusion-progress'] = read(root24/'queue.json')
    data['task24-fusion'] = [read(root24/name) for name in
                            (f'C3ns-s{s}-half-{task}.json' for s in (11,12,13,14)
                             for task in ('asd','adhd','ucla')) if accepted(root24/name)]
    queue = read(Q/'queue.json').get('active',{})
    jobs = {}
    for tag in (*G,'C3ns-long-half-s12','ID-C3ns-lambda0.001-s12',*JOBS):
        folder = job(tag)
        row = dict(state=status(tag),cpu_gate=accepted(folder/'smoke/restore-verified.json'))
        active = queue.get(tag,[])
        if active:
            row.update(pid=active[0],mode=active[1],gpu_mib=active[2])
        if tag in (*CAP25,ALLV):
            peak=folder/'measure/peak.json'
            current=folder/'train/progress.json'
            if accepted(peak):
                measured=read(peak)
                row['peak_reserved']=measured['peak_reserved']
                if tag==ALLV:
                    row['measured']={
                        name:dict(people=p['batch'],graphs=p['graphs'],nodes=sum(p['nodes']),
                                  peak_reserved=p['peak_reserved'])
                        for name,p in measured['cases'].items()
                    }
            if accepted(current):
                p=read(current)
                row['current_epoch'],row['current_step']=p['epoch'],p['updates']
                if 'graphs' in p:
                    row['current_graphs']=p['graphs']
        curve = folder/'train/metrics.json'
        if accepted(curve):
            latest=read(curve)[-1]
            row.update(epoch=latest['epoch'],steps=latest['updates'])
            if row['state']=='started':
                row['eta']=curve.stat().st_mtime+(terminal_epoch(tag)-latest['epoch'])*latest['seconds']
        if (tag in STANDARDIZED or tag=='Z3-ABCDz-long') and row['cpu_gate']:
            row['zscore_smoke']=read(folder/'smoke/restore-verified.json')['probes']
        if tag in CONTINUATIONS and row['cpu_gate']:
            row['continuation_smoke']=read(folder/'smoke/restore-verified.json')
        gate = OUT/f'{tag}-gate.json'
        if accepted(gate):
            row['readout_completed_at'] = int(gate.stat().st_mtime)
        out = Q/'eval'/tag/'reconstruction.json'
        if tag in G and accepted(out):
            row['reconstruction']=read(out)
        jobs[tag]=row
    lr = {}
    for tag, rate in LR_RATES.items():
        folder = job(tag)
        log = folder/'train/metrics.json'
        trail = read(log) if accepted(log) else []
        guard = folder/'train/status.json'
        row = dict(rate=rate,state=status(tag),cpu_gate=accepted(folder/'smoke/restore-verified.json'),
                   curve=[dict(epoch=r['epoch'],train=r['train'][1],validation=r['val_recon']) for r in trail])
        if accepted(guard):
            info = read(guard)
            # Only published aggregate scalar fields from the existing guard.
            row['stop'] = {k:info[k] for k in ('status','reason','epoch','step','mse','z_std') if k in info}
        smoke = folder/'smoke/restore-verified.json'
        if tag!=MODEL and accepted(smoke):
            row['cpu_probes'] = read(smoke)['probes']
        if tag==MODEL:
            official=folder/'train/done.json'
            reconstruction=Q/'eval'/tag/'reconstruction.json'
            if accepted(official) and accepted(reconstruction):
                rec=read(reconstruction)
                tasks = {t:data.get(f'{t}-split',{}) for t in ('asd','adhd','ucla')}
                if all(tasks.values()):
                    row['baseline'] = dict(rest=rec['rest'],mse=rec['mse'],tasks={
                        t:next(v['metrics'] for v in r['scores'] if v['model']==MODEL and v['representation']=='output')
                        for t,r in tasks.items()})
        if tag=='C3ns-s11-lr2p5e-5' and (school:=data.get('depth-lr-school')):
            phase=school['state']
            row['school_state']=phase
            if row['state']=='queued':
                row['state']={'training':'started','transferring':'started',
                              'failed':'failed','protected':'failed'}.get(phase,'queued')
        if tag in jobs:
            row.update({k:jobs[tag][k] for k in ('pid','mode','gpu_mib','eta') if k in jobs[tag]})
        lr[tag] = row
    fm14 = {}
    for tag in FM_JOBS:
        folder = job(tag)
        row = dict(cpu_gate=accepted(folder/'smoke/restore-verified.json'))
        failure=folder/'failed.json'
        done=folder/'train/done.json'
        measurement=folder/'measure/peak.json'
        if accepted(measurement):
            row['measure']=read(measurement)
            if tag in ('FM14-adhd','FM14-ucla'):
                row['measure'].setdefault('atlas','Power264')
                row['measure'].setdefault('nodes',264)
        if tag in queue:
            pid,mode,budget=queue[tag]
            row.update(state=mode,pid=pid,gpu_mib=budget)
        elif accepted(done):
            row['state']='complete'
        elif accepted(failure):
            row.update(state='failed',failure=read(failure))
        else:
            row['state']='queued'
        fm14[tag]=row
    return dict(receipts=data,jobs=jobs,learning_rates=lr,fm14=fm14)
