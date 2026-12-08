"""Task 19 group statistics and budget-arm forecasts for the ABCD meeting page."""
import json
from pathlib import Path

from abcd19 import ARMS,BASELINE
from seed12 import REFERENCES

D=Path(__file__).resolve().parent


def snapshot(cutoff):
    def read(p,default=None):
        if p.is_file() and p.stat().st_mtime<=cutoff:
            return json.loads(p.read_bytes())
        return default
    out={}
    for key,name in [('distribution','fc-distribution.json'),('fixed','fixed-191.json'),('cka','ucla-cka.json'),
                     ('distribution_progress','distribution-progress.json'),('cka_progress','cka-progress.json')]:
        result=read(D/'task19'/name)
        if result is not None:
            out[key]=result
    arms={}
    for tag,spec in ARMS.items():
        if tag in REFERENCES:
            continue
        p=D/'jobs'/tag
        hist=read(p/'train/metrics.json',[])
        progress=read(p/'train/progress.json',{})
        smoke=read(p/'smoke/restore-verified.json')
        failed=read(p/'train/status.json') or read(p/'failed.json')
        done=read(p/'train/done.json')
        e=D/'eval'/tag
        paired=read(D.parent/'task10a'/(tag+'-E20-controls.json'),{}).get(BASELINE)
        state='待 CPU 跨轮' if not smoke else '候排'
        if hist or progress:
            state='在跑'
        if failed:
            state='保护停或工程失败'
        if done:
            state='E20 已保存，待 CPU 读出'
        row=dict(spec=spec,state=state,completed_blocks=len(hist),budget_updates=progress.get('updates'),
                 peak_mib=round(read(p/'measure/peak.json',{}).get('peak_reserved',0)/2**20),
                 why=failed,smoke=bool(smoke))
        if state=='在跑' and progress:
            frac=progress['people_in_epoch']/progress['people_total']
            if progress['epoch']>len(hist) and frac>=.5:
                row['eta']=int(progress['time']+progress['seconds_in_epoch']*(21-progress['epoch']-frac)/frac)
            elif hist:
                curve=p/'train/metrics.json'
                row['eta']=int(curve.stat().st_mtime+(20-len(hist))*hist[-1]['seconds'])
        if done and paired:
            row['state']='读出已验收'
            row['paired']=paired
            row['by_dataset']=read(e/'by-dataset-mse.json',{}).get('models',{}).get(tag,{})
            row['reconstruction']=read(e/'reconstruction.json')
            row['disease']={t:read(e/(t+'.json')) for t in ('asd','adhd','ucla')}
            row['clear_auc_decline']=any(paired[t]['ci'][0][1]<0 for t in ('asd','ucla'))
        arms[tag]=row
    out['arms']=arms
    return out
