"""Task 15 C3 seed replications at the registered half rate."""
import os
from pathlib import Path
import sys

import torch

from weekend11 import T15_C3

D=Path(__file__).resolve().parent
T=D.parent/'task7-stable'

if __name__=='__main__':
    tag,mode=sys.argv[1:3]
    assert tag in T15_C3
    sys.path.insert(0,str(T))
    if mode!='smoke':
        cap=(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20
        torch.cuda.set_per_process_memory_fraction(min(1,cap/torch.cuda.get_device_properties(0).total_memory))
    trainer=T/'v2_train.py'
    source=trainer.read_text()
    for old,new in (
        ('rate=.00025 if args.stress else .0001','rate=.00025 if args.stress else .00005'),
        ('d=isolated_directory(args,original) if repairing else original',
         "d=D/'jobs'/tag/args.mode;cfg.update(task11=tag,entry_sha=digest(entry_path))"),
    ):
        assert source.count(old)==1,old
        source=source.replace(old,new)
    seed=tag.split('-')[1][1:]
    sys.argv=['v2_train.py',mode,'--stable','--decoder','tanh','--arm','pretrain-1L','--seed',seed,
              '--batch','16','--cohort','design-clean','--through',os.environ.get('THROUGH','20')]
    exec(compile(source,str(trainer),'exec'),dict(globals(),__file__=str(trainer),entry_path=Path(__file__)))
