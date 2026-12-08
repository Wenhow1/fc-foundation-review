"""Aggregate Task 17 training, paired scores and prospective decision rules."""
from pathlib import Path
import json

import numpy as np

from identity17 import ARMS, MAIN
from seed12 import REFERENCES

D=Path(__file__).resolve().parent


def snapshot(cutoff):
    def accepted(path):
        return path.is_file() and path.stat().st_mtime<=cutoff

    def read(path, initial=None):
        return json.loads(path.read_bytes()) if accepted(path) else initial

    def ident(tag):
        p=D/'id13-v2'/(tag+'-hits.private.npz')
        if not accepted(p):
            return None
        with np.load(p,allow_pickle=False) as x:
            return {k:x[k] for k in ('keys','same','cross','same_forward','same_reverse','cross_forward','cross_reverse')}

    def contrast_difference(a,b):
        assert np.array_equal(a['keys'],b['keys'])
        indices=np.random.default_rng(11).integers(72,size=(2000,72))
        differences={k:a[k]-b[k] for k in a if k!='keys'}
        differences['equal_same_cross']=(differences['same']+differences['cross'])/2
        return {k:[float(v.mean()),*np.quantile(v[indices].mean(1),[.025,.975])] for k,v in differences.items()}

    results={}
    for t,(weight,base,refs) in ARMS.items():
        if t in REFERENCES:
            continue
        job=D/'jobs'/t
        progress=read(job/'train/progress.json',{})
        history=read(job/'train/metrics.json',[])
        peak=read(job/'measure/peak.json',{})
        result=D.parent/'task10a'/(t+'-E20-controls.json')
        m=D/'eval'/t
        done=accepted(job/'train/done.json')
        smoke=accepted(job/'smoke/restore-verified.json')
        error=read(job/'failed.json') or read(job/'train/status.json')
        readout_failure=read(m/'task11-cpu-failed.json')
        state='failed' if error else 'readout_failed' if readout_failure else 'readout' if done else 'running' if progress else 'gpu_gate' if smoke else 'cpu_gate'
        fields=('epoch','updates','infonce_unweighted','batch_top1','projection_subject_sd',
                'gradient_norm_ratio','gradient_norm_ratio_weighted','val_recon','hard_negatives_mean')
        row=dict(state=state,weight=weight,base=base,refs=refs,main=MAIN[t],
                 progress={k:progress[k] for k in ('epoch','updates','people_in_epoch','people_total') if k in progress},
                 history=[{k:r.get(k) for k in fields} for r in history],
                 peak_mib=round(peak['peak_reserved']/2**20) if peak else None,error=error or readout_failure)
        if state=='running':
            if history:
                last=history[-1]['epoch']
                row['eta']=int((job/'train/metrics.json').stat().st_mtime+(20-last)*np.median([r['seconds'] for r in history[-3:]]))
            elif progress.get('people_in_epoch',0)>=400:
                elapsed=progress['seconds_in_epoch'];complete=progress['people_in_epoch'];total=progress['people_total']
                row['eta']=int(progress['time']+elapsed*(20*total-complete)/complete)
        if done and accepted(result):
            scores=read(result)
            target=ident(t)
            if target is not None:
                paired={}
                for ref in refs:
                    anchor=ident(ref)
                    if anchor is not None:
                        paired[ref]=contrast_difference(target,anchor)
                metrics={k:read(m/(k+'.json')) for k in ('asd','adhd','ucla')}
                recon=read(m/'reconstruction.json')
                row.update(identity={k:float(v.mean()) for k,v in target.items() if k!='keys'},
                           contrasts=paired,scores={r:v for r,v in scores.items() if r in refs},tasks=metrics,
                           reconstruction=recon)
                main=MAIN[t]
                if main in paired and main in scores and len(history)==20:
                    rest=scores[main]['rest_difference_pp'][0]
                    auc_gain={k:scores[main][k]['delta'][0] for k in metrics}
                    dif=paired[main]['equal_same_cross']
                    loss=[r['infonce_unweighted'] for r in history]
                    nonsaturated=loss[0]>loss[2]>loss[-1]
                    effective=rest>=-1 and dif[1]>0 and nonsaturated
                    row['decision']=dict(effective=bool(effective),strong=bool(effective and sum(v>=.01 for v in auc_gain.values())>=2),
                                       rest_difference_pp=rest,lower_ci_top1=dif[1],auc_gain=auc_gain,
                                       nonsaturated=bool(nonsaturated),loss_e1_e3_e20=[loss[0],loss[2],loss[-1]])
                    row['state']='complete'
        results[t]=row
    return results
