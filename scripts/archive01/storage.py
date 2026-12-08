"""Operate on one inventoried file at a time. Payloads go only between the two hosts."""
from pathlib import Path
from collections import defaultdict
import os,sys,json,stat,hashlib,re,time,shutil
BASE=Path('/root/autodl-tmp/fc/runs')
B=BASE/'arch25'
DEEP=Path('/root/task3-cpu-fits')
DEST=Path('/data2/project-user/neurostorm_2d/fc_foundation/archive_20261201/project')
OPS=BASE.parent/'ops/archive01'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def stamp(p):
    s=p.lstat()
    assert stat.S_ISREG(s.st_mode)
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
def used(paths):
    names={str(p) for p in paths}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if any(row.rsplit(None,1)[-1] in names for row in (proc/'maps').read_text().splitlines()):return True
            for fd in (proc/'fd').iterdir():
                try:
                    if os.readlink(fd) in names:return True
                except FileNotFoundError:pass
        except (FileNotFoundError,ProcessLookupError):pass
    return False
def inventory():
    files={}; keep={'E2','E22','D1024-2L','D512-2L','D1024-2L-seed13','D512-2L-seed12','D512-2L-seed13','E2-seed12','E2-seed13','M3','KFull','KSelect','KRandom','Mask75-seed11','Mask75-seed12','Mask75-seed13','D512-E21'}
    def add(p,category):
        if not p.is_symlink() and p.is_file():
            p=p.resolve();files[str(p)]=category
    for fold in (BASE/'task3_baselines30/private').glob('*/*/*.json'):
        if fold.parent.name not in ('bnt','brainnetcnn','braingnn'):continue
        pred=fold.with_suffix('.npz')
        if not pred.is_file() or sha(pred)!=json.loads(fold.read_text())['sha256']:continue
        fit=DEEP/'formal'/fold.parent.parent.name/fold.parent.name/fold.stem
        for p in fit.glob('*/*.pt'):add(p,'completed_cpu_fit')
    for arm in B.iterdir():
        train=arm/'train'
        if not (train/'done.json').is_file():continue
        if json.loads((train/'done.json').read_text()).get('epoch')!=20:continue
        hasreport=(B/'reports'/('allmetrics-'+arm.name+'.json')).exists()
        for p in train.glob('*.pt'):
            if arm.name in keep or not hasreport:
                if not re.fullmatch('epoch_0[01][0-9]\\.pt',p.name):continue
                if arm.name=='E2' and p.stem[-3:] in ('005','010','015'):continue
                if p.stat().st_nlink>1:continue
            add(p,'finished_training')
        if hasreport:
            for p in (arm/'smoke').glob('*.pt'):add(p,'completed_smoke')
        if hasreport and arm.name not in keep:
            for p in (B/'private'/arm.name).glob('*/features.npy'):add(p,'completed_feature_cache')
    for name in ['task33','nov24_grid','meeting1124_shallow','atlas_mask_screen','task29','task38','task21','task22','task32','task39']:
        for done in (BASE/name).rglob('done.json'):
            folder=done.parent
            if any(v in ('private','sealed','deps','repo') for v in folder.relative_to(BASE/name).parts):continue
            for p in folder.glob('epoch_*.pt'):
                if p.stat().st_nlink==1 and p.name!='epoch_020.pt':add(p,'historical_intermediate')
    groups=defaultdict(list)
    for name,category in files.items():
        p=Path(name);s=stamp(p);groups[(s[0],s[1])].append(dict(path=name,category=category,stamp=s))
    items=[]
    for g in groups.values():
        p=Path(g[0]['path'])
        if len(g)!=p.stat().st_nlink:continue
        items.append(g)
    items.sort(key=lambda g:(0 if g[0]['category']=='completed_cpu_fit' else 1,g[0]['path']))
    return items
def target(name):
    path=Path(name)
    assert path.is_absolute() and '..' not in path.parts and str(path).startswith(('/root/task3-cpu-fits/','/root/fc-','/root/autodl-tmp/fc/runs/','/dev/shm/fc-task5-smoke/'))
    p=DEST/path.relative_to('/');p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    assert p.resolve().is_relative_to(DEST)
    return p
def main():
    os.umask(0o077);mode=sys.argv[1]
    if mode=='inventory':
        data=inventory();p=OPS/'inventory.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data));tmp.replace(p);print(json.dumps(data));return
    g=json.loads(sys.argv[2]);paths=[Path(r['path']) for r in g]
    if mode in ('check','prune'):
        allowed={r['path']:r['stamp'] for group in json.loads((OPS/'inventory.json').read_text()) for r in group}
        assert all(allowed.get(str(p))==r['stamp'] for p,r in zip(paths,g))
        existing=[p for p in paths if p.exists()]
        if not existing:print('gone');return
        assert all(stamp(p)==allowed[str(p)] for p in existing)
        if used(existing):print('busy');return
        digest=sha(existing[0])
        if mode=='prune':
            assert digest==sys.argv[3] and existing[0].stat().st_nlink==len(existing)
            for p in existing:assert stamp(p)==allowed[str(p)]
            for p in existing:p.unlink()
        print(digest);return
    dests=[target(str(p)) for p in paths];p=dests[0];digest=sys.argv[3]
    if mode=='exists':print('yes' if p.is_file() and sha(p)==digest else 'no');return
    if mode=='receive':
        if p.exists():raise ValueError('existing destination differs')
        tmp=p.with_name(p.name+'.partial')
        with tmp.open('wb') as f:shutil.copyfileobj(sys.stdin.buffer,f,2**20);f.flush();os.fsync(f.fileno())
        assert sha(tmp)==digest
        tmp.replace(p)
    assert sha(p)==digest
    for dest in dests[1:]:
        if not dest.exists():os.link(p,dest)
        assert sha(dest)==digest
    with (DEST/'verified.jsonl').open('a') as f:
        f.write(json.dumps(dict(files=[str(x) for x in paths],sha256=digest,bytes=g[0]['stamp'][2],time=time.time()))+'\n');f.flush();os.fsync(f.fileno())
    print(digest)
if __name__=='__main__':main()
