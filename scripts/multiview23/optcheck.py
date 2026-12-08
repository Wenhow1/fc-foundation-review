import torch,json
from pathlib import Path
from unittest.mock import patch
from torch_geometric.data import Data
from runtime23 import *
from model23 import Views
r=next(r for r in worker.read(DATA/'index.private.json') if r['dataset']=='ADNI2' and r['split']=='train' and 'additional' in r)
items=list(worker.views(r,DATA,set()))
results={}
with patch.object(Data,'cuda',lambda g:g),patch.object(Views,'cuda',lambda g:g),patch.object(torch.Tensor,'cuda',lambda t:t):
    for arm in ('M1','M2','M3','M4'):
        c=config('C0');model=Model(c,arm);opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=.01)
        initial=[p.clone().detach() for p in model.parameters()]
        rec=update(model,opt,r,items,1,1600,c['lr'])
        assert rec['event'] is None and any(not torch.equal(p,old) for p,old in zip(model.parameters(),initial))
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        results[arm]=dict(parameters=sum(p.numel() for p in model.parameters()),finite_backward=True,updated=True)
print(json.dumps(results))
