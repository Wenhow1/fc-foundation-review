"""Five masked forwards followed by a person-wise mean of frozen node features."""
import os
import sys

import numpy as np
import torch
import grid_extract as ex
from frozen_stress import encode,models,rng,s,write,design,SelfPairReadout
from m1 import roi_mask


@torch.inference_mode()
def run(arm,task):
    ck=torch.load(s.BASE/arm/'train/epoch_020.pt',map_location='cpu',weights_only=False)
    assert ck['step']==82260
    cfg=ck['config'];m=design.Design(cfg);s.configure_encoder(m.encoder,qk_norm=True)
    m.load_state_dict(ck['model']);m.eval()
    dec=m.encoder.decoder;m.encoder.decoder=SelfPairReadout()
    models[arm]=(cfg,m,design.graph,dec)
    spec,rows,folds,views=ex.cohort(ex.FC/'data/coordinate_v2_task17/revision-6ibr87eg',ex.PRIVATE,ex.PUBLIC,task)
    assert len(rows)==ex.SIZES[task] and len(folds)==5
    folder=s.BASE/'private'/('ROI29-'+arm)/task
    folder.mkdir(exist_ok=True,parents=True)
    target=folder/'features.npy'
    width=models[arm][0]['width']
    binding=dict(roster=spec['roster_sha256'],sha256=ex.digest(s.BASE/arm/'train/epoch_020.pt'),n=len(rows),masks=5,seed=11)
    if target.exists():
        assert ex.read(folder/'features.json')==binding
        return
    replacements={}
    if task=='adhd':
        path=ex.FIX/'private/index.json'
        assert ex.digest(path)==ex.read(ex.FIX/'source.json')['index_sha256']
        replacements=ex.read(path)
        assert len(replacements)==114
    store=np.lib.format.open_memmap(folder/'partial.npy',mode='w+',dtype='float32',shape=(len(rows),len(views[0][0])*width))
    for i,(row,(fc,xyz,cell)) in enumerate(zip(rows,views,strict=True)):
        if row['key'] in replacements:
            ref=replacements[row['key']]
            path=ex.FIX/'private'/ref['file']
            assert ex.digest(path)==ref['sha256']
            fc=torch.from_numpy(np.load(path,allow_pickle=False))
        feats=[]
        for j in range(5):
            seed=int(rng('S4',row['key'],cell,j).integers(2**31))
            mask=roi_mask(fc,.293,seed)
            h=encode(arm,cell,fc,mask,xyz)[1]
            if i==0:
                for val in (-.9,.85):
                    assert torch.equal(h,encode(arm,cell,fc.masked_fill(mask,val),mask,xyz)[1])
            feats.append(h)
        vec=torch.stack(feats).mean(0).flatten()
        assert torch.isfinite(vec).all()
        store[i]=vec.numpy()
    store.flush();del store
    write(folder/'features.json',binding)
    os.replace(folder/'partial.npy',target)
if __name__=='__main__':run(*sys.argv[1:])
