"""Exercise the formal task 20 entry across two CPU invocations and a real resume."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess

import torch
from mask20 import ARMS, MASK_SPECS
from design_rest2_72 import read, save

D=Path(__file__).resolve().parent


def smoke(tag):
    root=D/'jobs'/tag
    root.mkdir(parents=True,exist_ok=True)
    folder=root/'smoke'
    checked=folder/'restore-verified.json'
    if checked.is_file():
        return
    try:
        with (root/'smoke.log').open('a') as log:
            for epoch in (1,2):
                subprocess.run(['bash',str(D/'run.sh'),'train_mask20.py',tag,'smoke'],
                               env=dict(os.environ,THROUGH=str(epoch),CUDA_VISIBLE_DEVICES=''),
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        history=read(folder/'metrics.json')
        assert [record['epoch'] for record in history]==[1,2]
        assert 0<history[0]['updates']<history[1]['updates']
        assert len(list(folder.glob('probe-*.json')))>=2
        for name, expected in (('epoch_001',1),('epoch_002',2),('last',2),('best',None)):
            ck=torch.load(folder/(name+'.pt'),map_location='cpu',mmap=True,weights_only=False)
            assert ck['epoch']==(expected or min(history,key=lambda x:x['val_recon'])['epoch'])
            assert ck['step']==history[ck['epoch']-1]['updates']
            assert ck['config']['task11']==tag and ck['config']['node_mask']==list(MASK_SPECS[tag])
            assert 'optimizer' in ck
        save(checked,dict(epoch=2,steps=[h['updates'] for h in history],
                          mse=[h['val_recon'] for h in history],finite=True))
    except Exception as error:
        save(root/'failed.json',dict(mode='cpu-gate',reason=str(error)))
        raise


if __name__=='__main__':
    os.umask(0o077)
    with (D/'preflight20.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(smoke,ARMS))
