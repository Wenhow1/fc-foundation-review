"""Time a private copy of an inner fold or resume the signed prompt jobs on CUDA."""
import os
from pathlib import Path
import sys
import time
import json
import shutil

os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['GFM_PROMPT_DEVICE']='cuda'
import torch
torch.cuda.init()  # Shared legacy CPU evaluation modules subsequently clear CUDA_VISIBLE_DEVICES.
torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
from brain_gfm import g,root,encode_inputs,np,Q
from external16.protocol import write,read

def benchmark(task):
    dev,_,index,_=g.cohorts()
    atlas=g.TASKS[task]
    _,ref,lookup=g.panel(task,dev[task])
    tr=encode_inputs([lookup[k] for k in ref['keys']],atlas,index,g.signed_order(task,atlas))
    y=np.array(ref['y'])
    a,b=next(iter(g.h.inner_partition(np.flatnonzero(np.array(ref['fold'])!=0),y,np.array(ref['keys']))))
    model=g.bound()
    model.requires_grad_(False)
    model.encoder.graph_prompt.requires_grad_(True)
    model.classifier.requires_grad_(True)
    parent=root/'gpu-bench'/str(time.time_ns())/task
    parent.mkdir(parents=True)
    source=root/task/'prompt/fold0/inner0/last.pt'
    epoch=0
    if source.exists():
        os.link(source,parent/'last.pt')
        epoch=torch.load(parent/'last.pt',weights_only=True,map_location='cpu')['history'][-1]['epoch']
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.time()
    out=g.training(model,tr,torch.tensor(y),a,b,atlas.lower(),parent,epoch+1,0,True)
    torch.cuda.synchronize()
    history=read(parent/'curves.json')
    assert history[-1]['epoch']==epoch+1 and np.isfinite(history[-1]['validation']['loss'])
    print(json.dumps(dict(task=task,source_epoch=epoch,seconds=time.time()-start,peak_mib=torch.cuda.max_memory_reserved()/2**20,
                          train_n=len(a),valid_n=len(b),start=start,end=time.time())),flush=True)

if __name__=='__main__':
    for task in sys.argv[1:]:
        benchmark(task)
