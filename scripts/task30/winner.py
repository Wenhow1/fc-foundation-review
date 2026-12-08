"""Read the exact checkpoint and per-scale source indexes in the task-29 handoff."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from cohorts import digest
from inputs import SelfPairReadout
from multiview23.model23 import Model,prepare
from common import HANDOFF,read

class WinnerEncoder(nn.Module):
    def __init__(self,cfg,weights,matrices):
        super().__init__()
        self.width=cfg["width"]
        self.model=Model(cfg,"M1",cfg["scale_sizes"])
        if cfg.get("qk_norm"):
            from fcfoundation.stable_gps import configure_encoder
            configure_encoder(self.model.encoder,qk_norm=True)
        self.model.load_state_dict(weights,strict=True)
        self.model.encoder.decoder=SelfPairReadout()
        self.matrices=matrices

    def forward(self,item):
        fc,xyz,cell=item
        dev=next(self.parameters()).device
        graph=prepare(fc,torch.zeros_like(fc,dtype=torch.bool),xyz,self.matrices(cell),"M1").to(dev)
        idx=torch.arange(len(fc),device=dev).expand(2,-1)
        return self.model(graph,idx).reshape(len(fc),self.width)

def factory(handoff=HANDOFF):
    h=read(handoff)
    path=Path(h["checkpoint"])
    assert h["seed"]==11 and h["epoch"]==20 and digest(path)==h["sha256"]
    ck=torch.load(path,map_location="cpu",weights_only=False)
    c=ck["config"]
    assert c==h["config"] and c["variant"]==h["winner"] and c["scales"]==h["scale_names"]
    assert c["width"]==512 and c["layers"]==4 and c["heads"]==8 and not c["shuffle_all"] and not c["shuffle_knowledge"]
    assert ck["step"]==82260 and len(ck["history"])==20
    matrices=matrix_reader(h,c)
    weights=ck["model"]
    return lambda pretrained:WinnerEncoder(c,weights,matrices)

def matrix_reader(h,c):
    banks=[]
    for scale,width in zip(c["scales"],c["scale_sizes"],strict=True):
        s=h["matrices"][scale]
        index=Path(s["index"])
        assert digest(index)==s["sha256"] and s["key"]==scale
        banks.append((Path(s["root"]),read(index),scale,width))
    @lru_cache(None)
    def matrices(cell):
        out=[]
        for root,index,key,width in banks:
            entry=index[cell]
            p=root/entry["file"]
            assert digest(p)==entry["sha256"]
            with np.load(p,allow_pickle=False) as z:
                a=z[key]
                assert a.shape[1]==width and np.isfinite(a).all()
                out.append(torch.from_numpy(a.copy()))
        return out
    return matrices
