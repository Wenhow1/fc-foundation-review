import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import design
import m3
import replicate
import sparse21

s=design.s
ARMS={'M3-seed12':12,'M3-seed13':13,'D512-E21':11}


def config(arm):
    base=design.config('D512-2L') if arm=='D512-E21' else m3.config('M3')
    return dict(base,architecture=arm,seed=ARMS[arm],tonight_sha=s.e.sha(Path(__file__)))


def graph(cfg,cell,fc,mask,xyz):
    g=design.graph(cfg,cell,fc,mask,xyz)
    if cfg['architecture']=='D512-E21':
        keep=sparse21.keep_edges(g.fine.edge_index,g.fine.edge_attr,len(fc))
        g.fine.edge_index=g.fine.edge_index[:,keep].contiguous()
        g.fine.edge_attr=g.fine.edge_attr[keep]
    return g


def factory(cfg):
    import torch, numpy as np, random
    seed=cfg['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    return design.Design(cfg)


def run(arm,mode):
    cfg=config(arm)
    with ExitStack() as stack:
        if arm.startswith('M3'):
            stack.enter_context(patch.object(s.grid,'edge_mask',m3.training_mask))
        if mode=='leak':
            with patch.object(design,'config',lambda _:cfg),patch.object(design,'graph',graph_for_check):
                design.check(arm)
            return
        for obj,key,val in ((s,'config',config),(s,'graph',graph),(s,'ScreenModel',factory),
                            (s.grid,'seed_for',lambda default,person,atlas,phase,epoch:replicate.original_seed_for(cfg['seed'],person,atlas,phase,epoch))):
            stack.enter_context(patch.object(obj,key,val))
        s.run(arm,mode)


base_graph=design.graph
def graph_for_check(cfg,cell,fc,mask,xyz):
    with patch.object(design,'graph',base_graph):
        return graph(cfg,cell,fc,mask,xyz)


if __name__=='__main__':run(*sys.argv[1:])
