"""Repeat the existing E2/D512 training engine with paired random seeds and original order."""
import random
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import design

s=design.s
e2_config=s.config
d_config=design.config
e2_model=s.ScreenModel
d_model=design.Design
graph_e=s.graph
original_seed_for=s.grid.seed_for

def identify(arm):
    base,rs=arm.rsplit('-seed',1)
    assert base in ('E2','D512-2L') and rs in ('12','13')
    return base,int(rs)

def config(arm):
    base,seed=identify(arm)
    cfg=e2_config('E2') if base=='E2' else d_config(base)
    return dict(cfg,seed=seed,replicate_sha=s.e.sha(Path(__file__)))

def factory(cfg):
    seed=cfg['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return (e2_model if cfg['architecture']=='E2' else d_model)(cfg)

def graph(cfg,*args):
    return (graph_e if cfg['architecture']=='E2' else design.graph)(cfg,*args)

def run(arm,mode):
    _,seed=identify(arm)
    def train_seed(default,person,atlas,phase,epoch):
        assert default==11 and phase=='train'
        return original_seed_for(seed,person,atlas,phase,epoch)
    with patch.object(s,'config',config),patch.object(s,'ScreenModel',factory),patch.object(s,'graph',graph),patch.object(s.grid,'seed_for',train_seed):
        s.run(arm,mode)
if __name__=='__main__':run(*sys.argv[1:])
