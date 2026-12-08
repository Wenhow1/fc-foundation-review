import sys
from unittest.mock import patch
import torch
import grid_extract as ex
import arms

arm,task=sys.argv[1:]
s=arms.s
path=s.BASE/arm/'train/epoch_020.pt'
ck=torch.load(path,map_location='cpu',weights_only=False)
cfg=arms.config(arm)
assert ck['config']==cfg and ck['step']==82260
with patch.object(ex.engine,'build_model',arms.factory),patch.object(ex.engine,'graph',arms.graph):
    ex.extract_checked(arm,task,False,path,cfg,ck,s.BASE)
