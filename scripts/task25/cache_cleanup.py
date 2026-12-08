"""Second approved batch, with content-bound regeneration checks and a private manifest."""
from pathlib import Path
import hashlib,json,os,re,shutil
from collections import Counter
r=Path('/root/autodl-tmp/fc')
q=r/'runs/task9';out=r/'ops/task25-1208';manifest=out/'delete-plan-batch2.json'
assert not manifest.exists()
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
files={};held=[]
def register(p,kind,source):
    if p.is_symlink() or not p.is_file() or p.stat().st_nlink!=1:
        held.append(str(p));return
    st=p.stat()
    files[str(p)]=dict(path=str(p),category=kind,sha256=sha(p),bytes=st.st_size,blocks=st.st_blocks*512,ino=st.st_ino,mtime=st.st_mtime_ns,retained=str(source))
for seed in (11,12,13):
    tag=f'C3-s{seed}-half';d=q/'common116'/tag
    weight=q/'jobs'/tag/'train/epoch_020.pt'
    if not weight.is_file() or not (q/'common116.py').is_file():continue
    signature=sha(weight)
    for p in d.glob('*.npy'):
        meta=p.with_suffix('.private.json')
        phase,name,*_=p.stem.split('-')
        complete=d/f'{phase}-{name}.json'
        if meta.is_file() and complete.is_file() and read(meta).get('checkpoint')==signature and read(complete).get('checkpoint')==signature and (d/f'{phase}-{name}.private.json').is_file():
            register(p,'A2',weight)
        else:held.append(str(p))
roots=[r/'runs/arch25/Mask75-seed11/train',r/'runs/arch25/Mask75-seed12/train',r/'runs/task7-k/K1/train',*(r/'runs/task29/confirm').glob('V4_*')]
for d in roots:
    final=d/'epoch_020.pt'
    if not final.is_file():continue
    for p in d.glob('*.pt'):
        if p.name=='last.pt' or re.fullmatch(r'epoch_0(0[1-9]|1[0-9])\.pt',p.name):register(p,'B',final)
manifest.write_text(json.dumps(list(files.values())))
(out/'held-batch2.json').write_text(json.dumps(held))
tot=Counter();before=shutil.disk_usage(r).free
for k,row in files.items():
    p=Path(k);s=p.stat();assert (s.st_ino,s.st_mtime_ns,s.st_size)==(row['ino'],row['mtime'],row['bytes'])
    p.unlink();tot[row['category']]+=row['blocks']
    with (out/'removed-batch2.jsonl').open('a') as h:print(json.dumps(row),file=h)
(out/'cleanup2.json').write_text(json.dumps(dict(before=before,after=shutil.disk_usage(r).free,freed=tot,count=len(files),held=len(held))))
