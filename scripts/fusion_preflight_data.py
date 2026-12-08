"""Open only whitelisted REST1 files and the 160 precheck participants' REST2."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from fusion_common import NODES, digest, read, sha, save, quadrant_assignment

def prepare(base,out):
    base=base.resolve()
    freeze=read(base/'line_a_20261116/freeze.json')
    path=base/'line_a_20261116/pairs.private.json'
    assert sha(path)==freeze['private_manifest_sha256']=='27734943be74efd1d65d307c11f760962c348a9df5d24094bb2fb647e523da8e'
    people=read(path);keys=[tuple(r['key']) for r in people]
    assert digest(keys)==freeze['ordered_keys_sha256'] and len(set(keys))==len(keys)==1593
    tune=[]
    for cohort,limit in [('A01',102),('A02',58)]:
        members=[i for i,k in enumerate(keys) if k[0]==cohort]
        tune+=sorted(members,key=lambda i:hashlib.sha256(('|'.join(('fusion-v1',*keys[i]))).encode()).digest())[:limit]
    tune=sorted(tune);fit=sorted(set(range(1593))-set(tune))
    assert len(fit)==1433 and len(tune)==160 and not set(fit)&set(tune)
    quadrants=quadrant_assignment(keys,tune)
    rows={'keys':keys,'fit':fit,'tune':tune,'quadrants':quadrants}
    save(out/'split.private.json',rows)
    rest1={n:np.lib.format.open_memmap(out/f'rest1_{n}.private.npy','w+',np.float32,(1593,n*(n-1)//2)) for n in NODES}
    rest2={n:np.lib.format.open_memmap(out/f'rest2_{n}.private.npy','w+',np.float32,(160,n*(n-1)//2)) for n in NODES}
    ix={i:k for k,i in enumerate(tune)}
    tri={n:np.triu_indices(n,1) for n in NODES};h=hashlib.sha256();exact={}
    for i,r in enumerate(people):
        cohort,person=keys[i];h.update(json.dumps(list(keys[i])).encode())
        assert len(r['views'])==5
        seen=set()
        for atlas,a,b,_ in r['views']:
            a,b=Path(a),Path(b)
            assert a.parent.parent.name=='rfMRI_REST1' and b.parent.parent.name=='rfMRI_REST2'
            assert a.is_relative_to(base/'intake_20261110/extracted'/cohort) and b.is_relative_to(base/'intake_20261110/extracted'/cohort)
            assert a.parent.parent.parent==b.parent.parent.parent and (person in a.parts or any(person in part for part in a.parts))
            x=np.loadtxt(a,dtype=np.float32);n=len(x);assert n in NODES and x.shape==(n,n) and np.isfinite(x).all()
            assert exact.setdefault(f'{cohort}_{n}',atlas)==atlas
            seen.add(n);h.update(atlas.encode());h.update(x.tobytes());rest1[n][i]=x[tri[n]]
            if i in ix:
                y=np.loadtxt(b,dtype=np.float32);assert y.shape==x.shape and np.isfinite(y).all()
                rest2[n][ix[i]]=y[tri[n]]
        assert seen==set(NODES)
        if i%200==0:print('inputs',i,flush=True)
    assert h.hexdigest()==freeze['input_sha256']['paired_rest1']
    for a in [*rest1.values(),*rest2.values()]:a.flush()
    save(out/'input_receipt.json',{'fit_n':len(fit),'tune_n':len(tune),'rest2_opened':len(tune)*5,
         'whitelist_sha256':sha(path),'split_sha256':sha(out/'split.private.json'),'rest1_sha256':h.hexdigest(),
         'exact_names':exact,'cache_hash':{p.name:sha(p) for p in sorted(out.glob('rest*.private.npy'))}})
if __name__=='__main__':prepare(*map(Path,sys.argv[1:]))
