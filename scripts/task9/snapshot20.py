"""Return Task 20's aggregate-only engineering and readout state."""
import json
from pathlib import Path

from mask20 import ARMS, MASK_SPECS, BASELINE


def snapshot(root, cutoff):
    def read(path):
        if path.is_file() and path.stat().st_mtime<=cutoff:
            return json.loads(path.read_bytes())
        return {}
    book={}
    for tag in ARMS:
        job=root/'jobs'/tag
        cpu=read(job/'smoke/restore-verified.json')
        error=read(job/'failed.json') or read(job/'train/status.json') or read(root/'eval'/tag/'task11-cpu-failed.json')
        done=read(job/'train/done.json')
        p=read(job/'train/progress.json')
        peak=read(job/'measure/peak.json')
        ready=read(root/'eval'/tag/'task20-summary.json')
        state=('completed' if ready else 'failed' if error else 'readout' if done else
               'running' if p else 'queued' if cpu else 'cpu')
        r=dict(state=state,cpu=cpu,mask=MASK_SPECS[tag],error=error)
        if peak:
            r['measured_mib']=round(peak['peak_reserved']/2**20)
        if p:
            r['epoch'],r['updates']=p['epoch'],p['updates']
            history=read(job/'train/metrics.json')
            fraction=p['people_in_epoch']/p['people_total']
            seconds=(p['seconds_in_epoch']/fraction if fraction>=.5 else
                     history[-1]['seconds'] if history else None)
            if seconds is not None and state=='running':
                r['eta']=int(p['time']+(21-p['epoch']-fraction)*seconds)
        if ready:
            r['result']=ready
        book[tag]=r
    return dict(models=book,baseline=BASELINE)
