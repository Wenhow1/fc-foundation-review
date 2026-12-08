"""Expose only aggregate progress and verified readouts for the two replications."""
import json
from pathlib import Path
from statistics import median

from seed12 import REFERENCES

D = Path(__file__).resolve().parent


def snapshot(cutoff):
    def read(path, default=None):
        if path.is_file() and path.stat().st_mtime <= cutoff:
            return json.loads(path.read_text())
        return default

    active = read(D / 'queue.json', {}).get('active', {})
    results = {}
    for tag, ref in REFERENCES.items():
        job, dest = D/'jobs'/tag, D/'eval'/tag
        train = job/'train'
        progress = read(train/'progress.json', {})
        history = read(train/'metrics.json', [])
        smoke = read(job/'smoke/restore-verified.json')
        train_receipt = train/'done.json'
        done = read(train_receipt)
        peak = read(job/'measure/peak.json', {})
        readout_receipt = dest/'seed12-summary.json'
        outcome = read(readout_receipt)
        error = (read(job/'failed.json') or read(train/'status.json')
                 or read(dest/'task11-cpu-failed.json'))
        active_row = active.get(tag)
        if outcome:
            state = 'accepted'
        elif error:
            state = 'failed'
        elif done:
            state = 'readout'
        elif progress or (active_row and active_row[1] == 'train'):
            state = 'training'
        elif smoke:
            state = 'gpu_gate'
        else:
            state = 'cpu_gate'
        row = dict(state=state, reference=ref, saved=len(history), updates=progress.get('updates'),
                   current_epoch=progress.get('epoch'), peak_mib=round(peak.get('peak_reserved', 0)/2**20),
                   reserved_mib=active_row[2] if active_row else None)
        if error:
            row['error'] = {k: error[k] for k in ('mode','reason','code','epoch','step','script') if k in error}
        if done:
            row['training_completed_at'] = int(train_receipt.stat().st_mtime)
        if outcome:
            row['metrics'] = outcome
            row['readout_completed_at'] = int(readout_receipt.stat().st_mtime)
        if state == 'training' and history:
            row['eta'] = int((train/'metrics.json').stat().st_mtime
                             + (20-len(history))*median(r['seconds'] for r in history[-3:]))
        elif state == 'training' and progress.get('people_in_epoch', 0) >= 400:
            seconds_per_person = progress['seconds_in_epoch'] / progress['people_in_epoch']
            row['eta'] = int(progress['time'] + seconds_per_person
                             * (20*progress['people_total']-progress['people_in_epoch']))
        results[tag] = row
    return results
