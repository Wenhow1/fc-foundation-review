"""Fixed nested stratified subsets of the signed, ordered v2.1 train rows."""
import hashlib
import json
from pathlib import Path
from fractions import Fraction
from collections import defaultdict

ROOT=Path('/root/autodl-tmp/fc')
OUT=ROOT/'runs/nov24_grid'
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    d=ROOT/'data/task21_scale/v21'
    src=(d/'index.private.json').read_bytes()
    assert sha(src)==json.loads((d/'receipt.json').read_text())['files']['index.private.json']
    train=[r for r in json.loads(src) if r['split']=='train']
    assert len(train)==len({(r['dataset'],r['id']) for r in train})==4113
    groups=defaultdict(list)
    for i,r in enumerate(train):
        rank=sha(json.dumps([11,r['dataset'],r['id']],separators=(',',':')).encode())
        groups[r['dataset']].append((rank,i))
    subsets={}
    for pct in (25,50):
        exact={d:Fraction(len(g)*pct,100) for d,g in groups.items()}
        quota={d:int(x) for d,x in exact.items()}
        n=(len(train)*pct+50)//100
        for d in sorted(groups,key=lambda d:(-(exact[d]-quota[d]),d))[:n-sum(quota.values())]:quota[d]+=1
        indices=sorted(i for d,g in groups.items() for _,i in sorted(g)[:quota[d]])
        assert len(indices)==n
        subsets[str(pct)]=dict(count=n,by_dataset=quota,train_row_ordinals=indices)
    assert set(subsets['25']['train_row_ordinals'])<set(subsets['50']['train_row_ordinals'])
    payload=dict(seed=11,index_sha256=sha(src),ordinal_base=0,subsets=subsets)
    (OUT/'subsets.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
