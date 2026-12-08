"""CPU verification using saved epoch-two state and the unchanged original sampler."""
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
import train38 as t
import engine as e
from train import seal
from fcfoundation.training import atomic_checkpoint

def main():
    reference=t.ROOT/'original_train38.py'
    assert e.sha(reference)==t.ORIGINAL_TRAINER
    import importlib.util
    spec=importlib.util.spec_from_file_location('original_task38',reference)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    rows=[r for r in e.read(e.DATA/'index.private.json') if r['split']=='train']
    manifest=e.read(e.FC/'runs/task37/private/scans.json')['people']
    group=old.groups(rows,manifest)
    for ep in (1,2,3):schedule=old.batches(group,ep)
    signature=t.schedule_digest(schedule)
    assert len(schedule)==748 and signature==t.schedule_digest(t.batches(t.groups(rows,manifest),3))
    for name in ('X0','X1','X2','X3'):
        d=t.ROOT/name;src=d/'epoch_002.pt';last=d/'last.pt'
        assert last.samefile(src)
        ck=torch.load(src,map_location='cpu',mmap=True,weights_only=False);h=ck['history']
        assert ck['step']==1496 and [r['epoch'] for r in h]==[1,2]
        lam=0 if name=='X0' else e.read(d/'cpu.json')['lambda']
        assert ck['binding']==[t.ORIGINAL_TRAINER,e.binding(),lam,name]
        assert ck['optimizer']['state'] and all(k in ck for k in ('torch_rng','cuda_rng','numpy_rng','python_rng'))
        try:json.dumps(h)
        except TypeError:pass
        else:raise AssertionError('Original failure did not reproduce')
        with tempfile.TemporaryDirectory(dir=d) as td:
            temp=Path(td);atomic_checkpoint(temp/'last.pt',ck);seal(temp,2,bool(h[-1]['best_now']),True)
            restored=torch.load(temp/'epoch_002.pt',map_location='cpu',weights_only=False,mmap=True)
            e.dump(temp/'epochs.json',dict(history=restored['history']))
            replay=e.read(temp/'epochs.json')['history']
            assert type(replay[-1]['best_now']) is bool and replay[-1]['hcp']['E']==list(h[-1]['hcp']['E'])
            assert replay[-1]['v21']['all']['E']==h[-1]['v21']['all']['E']
        e.dump(d/'epochs.json',dict(history=h))
        e.dump(d/'resume_epoch2.json',dict(checkpoint_sha256=e.sha(src),checkpoint_step=1496,epoch3_schedule_sha256=signature,offline_roundtrip=True))
if __name__=='__main__':main()
