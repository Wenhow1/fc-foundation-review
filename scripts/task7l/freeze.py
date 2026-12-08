"""Freeze the signed B11 training-only means in the two residual lanes."""
import sys,fcntl,json
from pathlib import Path
D=Path(__file__).resolve().parent;J=D.parent/'task7-j'
sys.path.insert(0,str(J))
import native
from residual import Clean,means,digest
data=Clean();data.use_double_holdout('Clean',design=True)
keys=json.loads((J/'approved-mean.private.json').read_text())['people']
assert keys==data.train and len(set(keys))==3717 and len(set(data.validation))==191 and not set(keys)&set(data.validation)
p=J/'formal-means.npz'
with p.with_suffix('.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);arr=means(p,keys,data)
    r=json.loads(p.with_suffix('.json').read_text())
    assert digest(p)==r['sha256'] and all(native.torch.isfinite(v).all() for v in arr.values())
    native.h.write(D/'means.json',dict(**r,validation=191,intersection=0))
