"""Keep paired seed machinery; only change the base to D1024-2L."""
import sys
from pathlib import Path
from unittest.mock import patch
import replicate as rep

s=rep.s
def identify(arm):
    base,seed=arm.rsplit('-seed',1)
    assert base=='D1024-2L' and seed in ('12','13')
    return base,int(seed)
def config(arm):
    base,seed=identify(arm)
    return dict(rep.d_config(base),seed=seed,wide_sha=s.e.sha(Path(__file__)))
def run(arm,mode):
    dump=s.e.dump
    def epoch_gate(path,obj):
        dump(path,obj)
        if mode=='train' and path==s.BASE/arm/'train/epochs.json' and obj['history'][-1]['epoch']<20 and (s.BASE/arm/'yield-at-epoch').exists():
            raise SystemExit(75)
    with patch.object(rep,'identify',identify),patch.object(rep,'config',config),patch.object(s.e,'dump',epoch_gate):
        rep.run(arm,mode)
if __name__=='__main__':run(*sys.argv[1:])
