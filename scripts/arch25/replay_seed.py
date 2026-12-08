"""Replay the requested two frozen checkpoints on CPU, in a separate output directory."""
import sys
from pathlib import Path
import numpy as np
base=Path('/root/autodl-tmp/fc/runs/arch25/seed_replay')
mode,arm,task=sys.argv[1:]
if mode=='extract':
    import grid_extract as ex
    import torch
    path=ex.checkpoint(arm)
    ck=torch.load(path,map_location='cpu',weights_only=False)
    source=ex.BASE/'private'/arm/task
    assert ex.digest(path)==ex.read(source/'features.json')['sha256']
    assert ck['config']['seed']==int(arm[-2:]) and ck['step']==82260 and ck['config']['qk_norm']
    ex.extract_checked(arm,task,False,path,ck['config'],ck,base)
    new=np.load(base/'private'/arm/task/'features.npy',mmap_mode='r')
    old=np.load(source/'features.npy',mmap_mode='r');assert new.shape==old.shape
    for v,w in zip(new,old):np.testing.assert_allclose(v,w,rtol=1e-5,atol=1e-5)
else:
    import classify as c
    previous=c.BASE/'private'/arm/task
    c.BASE=base;c.fit(arm,task)
    for i in range(5):
        with np.load(previous/f'fold{i}.npz') as a,np.load(base/'private'/arm/task/f'fold{i}.npz') as b:
            for name in ('tr','te'):np.testing.assert_array_equal(a[name],b[name])
            for name in ('test','inner'):np.testing.assert_allclose(a[name],b[name],atol=1e-5,rtol=1e-5)
    print('verified',arm,task,flush=True)
