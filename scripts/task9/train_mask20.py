"""Run the task-20 train-only node masks through the one-layer noSim entry."""
import inspect
import os
from pathlib import Path
import sys

import torch
from mask20 import ARMS, MASK_SPECS, NM0, P1B, NM30
from train14 import single_layer
from v2_model import inputs

D = Path(__file__).resolve().parent
T = D.parent/'task7-stable'


def thirty_percent():
    # Reuse the exact official input preparation and preserve the RNG draw order.
    source = inspect.getsource(inputs)
    for old, new in (('<.2,0.)','<.3,0.)'), ('generator)>=.2','generator)>=.3')):
        assert source.count(old)==1, old
        source = source.replace(old,new)
    scope=dict(inputs.__globals__)
    exec(compile(source,inspect.getsourcefile(inputs),'exec'),scope)
    return scope['inputs']


def main():
    tag, mode = sys.argv[1:3]
    assert tag in ARMS and mode in ('smoke','measure','train')
    if mode!='smoke':
        budget=(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20
        torch.cuda.set_per_process_memory_fraction(min(1,budget/torch.cuda.get_device_properties(0).total_memory))
    mask30=thirty_percent() if tag==NM30 else None

    def masked_inputs(cell,fc,xyz,hidden,generator,drop):
        source=mask30 if drop and mask30 is not None else inputs
        row=source(cell,fc,xyz,hidden,generator,drop and tag!=NM0)
        if drop and tag==P1B:
            selected=torch.rand(len(row[1]),generator=generator)<MASK_SPECS[tag][1]
            row[1][selected]=0.
        return row

    trainer=T/'v2_train.py'
    source=trainer.read_text()
    replacements={
        'model = V2(args.arm).to(device)':'model = single_layer().to(device)',
        'rate=.00025 if args.stress else .0001':'rate=.00005',
        "d=isolated_directory(args,original) if repairing else original":
            "d=D/'jobs'/tag/args.mode;cfg.update(task11=tag,entry_sha=digest(entry),node_mask=mask_spec)",
        'g = inputs(*args, not validation and arm != "noNodeMask")':
            'g = masked_inputs(*args, not validation and arm != "noNodeMask")',
    }
    for old,new in replacements.items():
        assert source.count(old)==1, old
        source=source.replace(old,new)
    sys.argv=['v2_train.py',mode,'--stable','--decoder','tanh','--arm','noSim','--seed','11',
              '--batch','16','--cohort','design-clean','--through',os.environ.get('THROUGH','20')]
    exec(compile(source,str(trainer),'exec'),dict(globals(),__file__=str(trainer),entry=Path(__file__),
         tag=tag,masked_inputs=masked_inputs,mask_spec=list(MASK_SPECS[tag])))


if __name__=='__main__':
    main()
