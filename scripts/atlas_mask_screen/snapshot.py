"""Write a bounded, aggregate training snapshot for the overnight meeting handoff."""
import datetime
import json
import subprocess
import time
from pathlib import Path
R=Path('/root/autodl-tmp/fc/runs/atlas_mask_screen')
zone=datetime.timezone(datetime.timedelta(hours=8))
target=datetime.datetime(2026,11,24,9,55,tzinfo=zone)
while (target-datetime.datetime.now(zone)).total_seconds()>0:
    time.sleep(min(60,max(1,(target-datetime.datetime.now(zone)).total_seconds())))
out={}
for a,n in [('holdV4','V4_11'),('holdV0','V0_11'),('mask25','X0'),('mask75','X0')]:
    d=R/a/'train'/n
    def read(p,default):return json.loads(p.read_text()) if p.exists() else default
    h=read(d/'epochs.json',{}).get('history',[])
    out[a]=dict(completed_epochs=len(h),progress=read(d/'pace.json',{}),REST2=h[-1]['hcp']['E'][1] if h else None,
                probes_completed=len(list((d/'probes').glob('*.private.npz'))),done=(d/'done.json').exists())
(R/'reports/meeting_1124_0955.json').write_text(json.dumps(out,indent=2)+'\n')
