import sys,os
from pathlib import Path
from unittest.mock import patch
import torch
import grid_extract as ex
import experiment5 as e

arm,task=sys.argv[1:];cfg=e.config(arm);b=e.s.BASE
path=b/arm/'train/epoch_020.pt';ck=torch.load(path,map_location='cpu',weights_only=False)
assert ck['config']==cfg and ck['step']==82260
tmp=Path('/dev/shm/fc-task5-features')
with patch.object(ex.engine,'build_model',e.model),patch.object(ex.engine,'graph',e.design.graph if 'design_sha' in cfg else e.pilot.graph):
    ex.extract_checked(arm,task,False,path,cfg,ck,tmp)
src=tmp/'private'/arm/task;dst=b/'private'/arm/task;dst.mkdir(exist_ok=True,parents=True)
for name in ('features.npy','features.json'):
    q=dst/name
    if not q.is_symlink():q.symlink_to(src/name)
    assert q.resolve()==src/name
