"""Delete only unchanged, approved intermediate files with an independent terminal checkpoint."""
import hashlib,json,os,re,shutil
from pathlib import Path
from collections import Counter
root=Path('/root/autodl-tmp/fc')
out=root/'ops/task25-1208'
plan=out/'delete-plan.json'
items={}
held=[]
def add(f,category):
    if f.is_symlink() or not f.is_file() or f.stat().st_nlink!=1: return
    if not (f.parent/'epoch_020.pt').is_file() or (f.parent/'epoch_020.pt').stat().st_size<1000000:
        held.append(str(f));return
    st=f.stat()
    with f.open('rb') as h: sha=hashlib.file_digest(h,'sha256').hexdigest()
    items[str(f)]=dict(path=str(f),size=st.st_size,blocks=512*st.st_blocks,ino=st.st_ino,mtime=st.st_mtime_ns,sha256=sha,category=category)
assert not plan.exists()
for row in json.loads((root/'ops/repair-20261208/archive-plan.json').read_text()):
    f=root/row['source']
    if re.fullmatch(r'epoch_(005|010|015)\.pt',f.name) and f.exists() and [f.stat().st_dev,f.stat().st_ino,f.stat().st_size,f.stat().st_mtime_ns]==row['stamp']:
        add(f,'A1')
for tag in ('J4-half','J4-original','J4-s12-half','K1-s12-half','N1','ID1a','ID1b'):
    d=root/'runs/task9/jobs'/tag/'train'
    if not (d/'done.json').exists() or not (root/'runs/task9/eval'/tag/'complete.json').exists():continue
    for f in d.glob('*.pt'):
        if f.name=='last.pt' or re.fullmatch(r'epoch_0(0[1-9]|1[0-9])\.pt',f.name): add(f,'B')
plan.write_text(json.dumps(list(items.values())))
(out/'held.json').write_text(json.dumps(held))
before=shutil.disk_usage(root).free
total=Counter()
for row in items.values():
    f=Path(row['path'])
    st=f.stat()
    assert (st.st_ino,st.st_mtime_ns,st.st_size)==(row['ino'],row['mtime'],row['size'])
    f.unlink()
    total[row['category']]+=row['blocks']
    with (out/'removed.jsonl').open('a') as h:print(json.dumps(row),file=h)
report=dict(before=before,after=shutil.disk_usage(root).free,freed=total,count=len(items),held=len(held))
(out/'cleanup.json').write_text(json.dumps(report))
print(report)
