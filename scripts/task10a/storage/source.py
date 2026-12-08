"""Allowlisted source-side checks for the Dec 4 completed-run archive."""
import hashlib,json,os,re,stat,sys
from pathlib import Path
from collections import Counter

BASE=Path('/root/autodl-tmp/fc/runs')
OPS=BASE.parent/'ops/archive-task10a'
SKIP={1,2,5,10,15,20}
GROUPS={'task6-repair1202','task6-architecture02','task6-profile-mask50-1203','task6-depth-lr1203','task6-abcd-budget1203'}
def read(p):return json.loads(p.read_bytes())
def stamp(p):
    s=p.lstat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_nlink]
def permitted(p):
    if p.resolve()!=p or not p.is_relative_to(BASE) or not stat.S_ISREG(p.lstat().st_mode) or p.stat().st_nlink!=1:return False
    parts=p.relative_to(BASE).parts
    if parts[0]=='nov24':
        if len(parts)!=7 or parts[1:3]!=('private','B4') or p.name not in ('common.npy','native.npy') or parts[5] not in ('11','12','13'):return False
        return (p.parent/'done.json').is_file() and (BASE/'nov24'/('B4_'+parts[3]+'.state')).read_text().strip()=='complete' and (BASE/'nov24/reports'/('B4_'+parts[3]+'_paired.tsv')).is_file()
    m=re.fullmatch(r'epoch_(\d{3})\.pt',p.name)
    if not m or int(m[1]) in SKIP or int(m[1])>=20:return False
    if parts[0]=='task29':
        return len(parts)==4 and parts[1]=='confirm' and parts[2] in ('V4_11','V4_12','V4_13','V4_11_random') and read(p.parent/'completed.json')['epoch']==20 and (p.parent/'epoch_020.pt').is_file()
    return parts[0] in GROUPS and parts[1]=='train' and read(p.parent/'done.json')['epoch']==20 and (p.parent/'epoch_020.pt').is_file()
def busy(p):
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if str(p) in (proc/'maps').read_text():return True
            for fd in (proc/'fd').iterdir():
                try:
                    if os.readlink(fd)==str(p):return True
                except OSError:pass
        except (PermissionError,FileNotFoundError,ProcessLookupError):pass
    return False
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(4*2**20),b''):h.update(buf)
    return h.hexdigest()
if sys.argv[1]=='inventory':
    links=set()
    for root in ('/root','/dev/shm'):
        for folder,dirs,files in os.walk(root,followlinks=False):
            for n in dirs+files:
                p=Path(folder)/n
                if p.is_symlink():
                    try:links.add(p.resolve())
                    except (OSError,RuntimeError):pass
    rows=[]
    for group in sorted(GROUPS|{'nov24','task29'}):
        pattern='private/B4/*/*/*/*.npy' if group=='nov24' else 'confirm/*/epoch_*.pt' if group=='task29' else 'train/**/epoch_*.pt'
        for p in (BASE/group).glob(pattern):
            if permitted(p) and p not in links and not any(x in links for x in p.parents if x.is_relative_to(BASE/group)):
                rows.append(dict(path=str(p.relative_to(BASE)),stamp=stamp(p),blocks=p.stat().st_blocks*512))
    rows.sort(key=lambda r:(0 if r['path'].startswith('nov24/') else 1,r['stamp'][2],r['path']))
    assert rows and not (OPS/'manifest.json').exists()
    (OPS/'manifest.json').write_text(json.dumps(rows,indent=1))
    counts=Counter();physical=Counter()
    for x in rows:k=x['path'].split('/')[0];counts[k]+=1;physical[k]+=x['blocks']
    print(json.dumps(dict(files=counts,physical_bytes=physical,manifest_sha256=sha(OPS/'manifest.json'),data_free=os.statvfs(BASE).f_bavail*os.statvfs(BASE).f_frsize)))
else:
    key=sys.argv[2];r=next(x for x in read(OPS/'manifest.json') if x['path']==key);p=BASE/key
    assert permitted(p) and stamp(p)==r['stamp'] and not busy(p)
    h=sha(p)
    if sys.argv[1]=='release':
        assert sys.argv[3]==h and stamp(p)==r['stamp'] and not busy(p)
        marker=p.with_suffix(p.suffix+'.at-school.json');tmp=marker.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(sha256=h,bytes=r['stamp'][2],archive='/data2/project-user/neurostorm_2d/fc_foundation/archive_20261201/project/root/autodl-tmp/fc/runs/'+key)))
        tmp.replace(marker);p.unlink()
    else:assert sys.argv[1]=='hash'
    print(h)
