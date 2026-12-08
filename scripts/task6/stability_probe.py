"""Evaluate projector variation on the same two fixed atlas views of held-out Clean subjects."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from v2_train import Clean, ROOT, V2, dump

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2); torch.manual_seed(11)
    data=Clean()
    candidates=sorted(k for k in data.validation if k.startswith('ABIDE-I/') and
                      {'AAL116','CC200'}.issubset(data.rows[k]['atlases']))
    people=np.random.RandomState(121).choice(candidates,12,replace=False)
    views=[]
    for key in people:
        by_atlas={v[0]:v for v in data.views(key)}
        for a in ('AAL116','CC200'):
            v,_,_=data.example(key,by_atlas[a],0,0,'full',True)
            views.append(v)
    model=V2('full').eval()
    records=[]
    for step in (0,400):
        if step:
            ck=torch.load(args.path/'last.pt',map_location='cpu',weights_only=False)
            assert ck['step']==step and ck['bind']['steps']==step
            model.load_state_dict(ck['model'])
            del ck
        pooled=torch.stack([v[2].pool@model.encode([v])[0] for v in views])
        for layer,features in [('encoder',pooled),('projector',model.projector(pooled))]:
            z=normalize(features,dim=1)
            cross=z[0::2]@z[1::2].T
            excluding=~torch.eye(len(people),dtype=torch.bool)
            records.append(dict(step=step,layer=layer,people=len(people),z_std=z.std(0,unbiased=False).mean().item(),
                                same_person=cross.diag().mean().item(),other_person=cross[excluding].mean().item()))
    dump(args.path/'fixed_probe.json',records)
if __name__=='__main__':main()
