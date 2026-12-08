"""D512 baseline with a per-training-view ROI mask; all evaluators keep native masks."""
from pathlib import Path
from unittest.mock import patch
import sys
import torch
import design

base_config=design.config

def config(arm):
    assert arm=='M1'
    return dict(base_config('D512-2L'),architecture=arm,roi_fraction=.293,
                masking_sha=design.s.e.sha(Path(__file__)))

def roi_mask(fc,fraction,seed):
    n=len(fc)
    generator=torch.Generator(device=fc.device).manual_seed(seed)
    nodes=torch.randperm(n,generator=generator,device=fc.device)[:int(n*.293+.5)]
    hidden=torch.zeros(n,dtype=torch.bool,device=fc.device)
    hidden[nodes]=True
    return ((hidden[:,None]|hidden[None,:]) & torch.isfinite(fc) & torch.isfinite(fc.T)).fill_diagonal_(False)

if __name__=='__main__':
    arm,mode=sys.argv[1:]
    with patch.object(design.s.grid,'edge_mask',roi_mask):
        if mode=='leak':
            for n in (116,268,416):
                mask=roi_mask(torch.ones(n,n),.5,11)
                nodes=mask.sum(1)==n-1
                assert int(nodes.sum())==int(n*.293+.5)
                assert torch.equal(mask,(nodes[:,None]|nodes[None,:]).fill_diagonal_(False))
            with patch.object(design,'config',config):design.check(arm)
        else:
            with patch.object(design.s,'config',config),patch.object(design.s,'graph',design.graph),patch.object(design.s,'ScreenModel',design.Design):
                design.s.run(arm,mode)
