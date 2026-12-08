"""Check actual mild masks before fitting the fusion networks, using geometry and split IDs only."""
import csv,gzip,itertools,sys
from pathlib import Path

import numpy as np
import torch
from fcfoundation.training import seed_all
from fusion_common import NODES,read,save,sha
from fusion_network import FusionNet
from fusion_network_run import Data,gate
from fusion_spatial_masks import mild_pairs


def audit(base,out):
    seed_all(11)
    data=Data(base,out)
    meta=read(base/'stage1_scale_20261111/run/split.private.json')
    val=list(map(tuple,meta['validation']))
    assert len(val)==72 and not (set(val)&set(data.keys)) and not ((set(val)|set(data.keys))&set(map(tuple,meta['test'])))
    model=FusionNet().eval()
    with torch.no_grad():
        for k in (48,80,112):
            for mild in (False,True):
                gate(data,model,k,mild)
    # Each D is a union of exactly validated pair masks. Check actual resulting counts for every participant.
    path=out/'mild_geometry.private.tsv.gz'
    with gzip.open(path,'wt') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['phase','epoch','index','atlas','score_edges','visible_edges','isolated_nodes'])
        for phase,keys,epochs in [('fit',data.keys,range(1,11)),('validation',val,['fixed'])]:
            for epoch in epochs:
                for i,key in enumerate(keys):
                    selected=mild_pairs(key,phase,epoch)
                    for n in NODES:
                        v,s=data.masks(key[0],n,selected,True)
                        ij=data.geo.tri[n]
                        touched=np.logical_or(np.bincount(ij[0][v],minlength=n)>0,np.bincount(ij[1][v],minlength=n)>0)
                        w.writerow([phase,epoch,i,n,int(s.sum()),int(v.sum()),n-int(touched.sum())])
                print('geometric gate',phase,epoch,flush=True)
    save(out/'mask_gate.json',{'passed':[1,2,3,4,5],'candidate_precheck_gate':sha(base/'fusion_linear_b678ce9/gate.json'),
        'fit_and_validation_mask_stats_sha256':sha(path),'fit_people':1593,'validation_ids_only':72,
        'mild_train_masks':1593*10*5,'mild_validation_masks':72*5})
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
