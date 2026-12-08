"""Sample GPU process peaks and write first-epoch receipts for this placement only."""
import json,os,subprocess,sys,time
from pathlib import Path
base=Path(sys.argv[1]);arms=sys.argv[2:]
def write(p,data):
    tmp=p.with_suffix('.observer-tmp');tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(p)
peaks={}
while True:
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    device=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()[0]
    now=time.strftime('%F %T %z')
    for a in arms:
        d=base/a
        if not d.exists():continue
        p=d/'measured_run.json'
        if a not in peaks:peaks[a]=json.loads(p.read_text())['sampled_gpu_MiB'] if p.is_file() else 0
        for rec in gpu.splitlines():
            pid,mem=[x.strip() for x in rec.split(',')]
            try:
                cmd=(Path('/proc')/pid/'cmdline').read_bytes().split(b'\0')
                if not any(x.endswith((b'/design.py',b'/control.py')) for x in cmd) or [a.encode(),b'train']!=[x for x in cmd if x][-2:]:continue
                peaks[a]=max(peaks[a],int(mem))
            except (OSError,ValueError):continue
        history=d/'train/epochs.json'
        if not peaks[a] and not history.exists():continue
        rows=json.loads(history.read_text())['history'] if history.exists() else []
        data=dict(time=now,device=device,sampled_gpu_MiB=peaks[a],epoch_seconds=[r['seconds'] for r in rows])
        write(p,data)
        if rows and not (d/'first_epoch.json').exists():
            sec=rows[0]['seconds']
            write(d/'first_epoch.json',dict(**data,first_epoch_seconds=sec,estimated_total_training_hours=20*sec/3600,
                                           estimate_over_24h=sec*20>86400))
    if all((base/a/'train/done.json').exists() for a in arms):break
    time.sleep(5)
