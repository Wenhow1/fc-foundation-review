"""Single-factor Task 21 variants through the formal C3ns-half training entry."""
import inspect
import os
from pathlib import Path
import sys

import torch
from torch import nn

from task21 import ABLATIONS, NM50, PFOLD, COORD
from train14 import single_layer
from v2_model import inputs

D = Path(__file__).resolve().parent
T = D.parent/'task7-stable'


def model_for(tag):
    model = single_layer()
    if tag == PFOLD:
        model.profiles = nn.ModuleDict({
            atlas: nn.Linear(2*(layer.in_features-1), 512, bias=False)
            for atlas, layer in model.profiles.items()})
    elif tag == COORD:
        model.position[1] = nn.Identity()
    return model


def inputs_for(tag):
    if tag == COORD:
        return inputs
    if tag == PFOLD:
        def old_profile(cell, fc, xyz, hidden, generator, drop):
            atlas, values, graph = inputs(cell, fc, xyz, hidden, generator, drop)
            n = len(values)
            off_diag = ~torch.eye(n, dtype=torch.bool, device=values.device)
            mask = torch.zeros_like(values)
            mask[tuple(graph.edge_index)] = 1
            # Old D layout marks observed edges; node dropout still zeros the value branch.
            packed = torch.cat((values[off_diag].reshape(n,-1), mask[off_diag].reshape(n,-1)), dim=1)
            return atlas, packed, graph
        return old_profile
    assert tag == NM50
    source = inspect.getsource(inputs)
    for old, new in (('<.2,0.)','<.5,0.)'), ('generator)>=.2','generator)>=.5')):
        assert source.count(old)==1,old
        source = source.replace(old,new)
    scope = dict(inputs.__globals__)
    exec(compile(source, inspect.getsourcefile(inputs), 'exec'), scope)
    return scope['inputs']


def main():
    tag, mode = sys.argv[1:3]
    assert tag in ABLATIONS and mode in ('smoke','measure','train')
    if mode != 'smoke':
        budget = (int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20
        torch.cuda.set_per_process_memory_fraction(min(1,budget/torch.cuda.get_device_properties(0).total_memory))
    trainer=T/'v2_train.py'
    source=trainer.read_text()
    changes = {
        'model = V2(args.arm).to(device)': 'model = model_for(tag).to(device)',
        'rate=.00025 if args.stress else .0001': 'rate=.00005',
        'd=isolated_directory(args,original) if repairing else original':
            "d=D/'jobs'/tag/args.mode;cfg.update(task11=tag,task21=tag,entry_sha=digest(entry))",
        'g = inputs(*args, not validation and arm != "noNodeMask")':
            'g = task21_inputs(*args, not validation and arm != "noNodeMask")',
    }
    for old,new in changes.items():
        assert source.count(old)==1,old
        source=source.replace(old,new)
    sys.argv=['v2_train.py',mode,'--stable','--decoder','tanh','--arm','noSim','--seed','11',
              '--batch','16','--cohort','design-clean','--through',os.environ.get('THROUGH','20')]
    exec(compile(source,str(trainer),'exec'),dict(globals(),__file__=str(trainer),
         tag=tag,entry=Path(__file__),task21_inputs=inputs_for(tag)))


if __name__ == '__main__':
    main()
