"""Inspect or yield only an exact registered worker after a durable epoch."""
import os,sys,json,signal
from pathlib import Path
root=Path(__file__).resolve().parents[2]
tag=sys.argv[1]
assert tag.startswith(('t33-','t38-','t39-')) and tag!='t33-V4_12'
job=json.loads((root/'queue/jobs'/f'{tag}.json').read_text())
d=Path(job['pace_file']).parent; ck=d/'last.pt'
if not ck.is_file() or not (d/'epochs.json').exists():sys.exit(3)
rec=json.loads((root/'queue/active'/f'{tag}.json').read_text());pid=rec['pid'];p=Path('/proc',str(pid))
assert p.stat().st_uid==os.getuid() and (p/'stat').read_text().split()[21]==rec['boot_start']
assert d.name.encode() in (p/'cmdline').read_bytes().split(b'\0') and not (d/'done.json').exists()
if tag.startswith('t33-'):
    import torch
    state=torch.load(ck,weights_only=False,map_location='cpu',mmap=True)
    h=state['history'];epoch=len(h)
    if not epoch or state['step']!=epoch*4113 or not state['optimizer']['state']:sys.exit(3)
    saved=d/f'epoch_{epoch:03}.pt'
    if not saved.exists() or not saved.samefile(ck):sys.exit(3)
    if not all(k in state for k in ('model','python_rng','torch_rng','cuda_rng','numpy_rng')):sys.exit(3)
    if len(json.loads((d/'epochs.json').read_text())['history'])!=epoch:sys.exit(3)
os.kill(pid,signal.SIGTERM)
