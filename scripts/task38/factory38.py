"""Frozen pre-projection M5 node encoder for the task37 and task30 CPU interfaces."""
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from torch import nn
from inputs import SelfPairReadout
from multiview23.model23 import Model,prepare
class Frozen(nn.Module):
    def __init__(self,ck):
        super().__init__();self.model=Model(ck['config'],'M5')
        self.model.load_state_dict({k[6:]:v for k,v in ck['model'].items() if k.startswith('model.')},strict=True)
        self.model.encoder.decoder=SelfPairReadout();self.width=256
    @lru_cache(None)
    def matrices(self,cell):
        out=[]
        for s in ('Yeo7_strict','Yeo17_strict','CAB12','Schaefer100'):
            root=Path('/root/autodl-tmp/fc/ops/task29/inputs')/('fine' if s=='Schaefer100' else 'base')
            rec=json.loads((root/'index.json').read_text())[cell];p=root/rec['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==rec['sha256']
            with np.load(p) as z:out.append(torch.from_numpy(z[s].copy()))
        return out
    def node_matrix(self,values,n):
        nodes=values.reshape(n,self.width)
        if not torch.isfinite(nodes).all():raise ValueError("Non-finite frozen node embeddings")
        return nodes
    def forward(self,item):
        x,xyz,cell=item;g=prepare(x,torch.zeros_like(x,dtype=torch.bool),xyz,self.matrices(cell),'M5')
        return self.node_matrix(self.model(g,torch.arange(len(x)).expand(2,-1)),len(x))
def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert len(ck['history'])==10 and ck['config']['width']==256
    return Frozen(ck).eval()
