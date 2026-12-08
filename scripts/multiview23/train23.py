"""One prespecified ten-epoch arm; also supports CPU-only parity/readback before launch."""
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from collections import defaultdict
from unittest.mock import patch
import numpy as np
import torch
import gps_stability_run as stable
import worker
from runtime23 import Model,prepare,update,get_matrices,arm_matrices,INDEX,DATA,config
from data import ATLAS,views

RUN=Path(os.environ['FC_MV_RUN'])
SIZES={116:'Schaefer116',246:'BN246',349:'Gordon349',379:'Glasser379',416:'Schaefer416'}
def coverage(cell):
    matrices=get_matrices(cell,False)
    return float(np.mean([(m.sum(1)>0).float().mean().item() for m in matrices]))

@torch.inference_mode()
def hcp(model,cache,tables,ep,dest):
    ds='HCP-Aging'
    def builder(fc,mk,table,_):
        return prepare(fc,mk,table['true'],arm_matrices(ds+'/'+SIZES[len(fc)],model.arm),model.arm)
    import hashlib
    from gps_baseline_v1 import CONTEXT,make_mask
    from gps_capacity_run import V1
    h=hashlib.sha256();z=np.empty((72,5,2))
    stats=[[] for layer in model.encoder.layers]
    expected_nodes=[0]
    def capture(k):
        def hook(module,args,kw):
            if args[0].shape[1]!=expected_nodes[0]:return
            _,p=module.forward(*args,**dict(kw,need_weights=True,average_attn_weights=False))
            entropy=-(p*p.clamp_min(1e-38).log()).sum(-1).mean()/math.log(p.shape[-1])
            stats[k].append(torch.stack((entropy,(p.amax(-1)>=.95).float().mean())).cpu().numpy())
        return hook
    handles=[layer.attn.register_forward_pre_hook(capture(i),with_kwargs=True) for i,layer in enumerate(model.encoder.layers)]
    try:
        for i,(a,b) in enumerate(zip(cache['validation'],cache['second'])):
            assert a['subject_key']==b['subject_key']
            for j,(v,v2) in enumerate(zip(a['views'],b['views'])):
                assert v['atlas_id']==v2['atlas_id']
                fc=v['fc'];expected_nodes[0]=len(fc);mk=make_mask(a,v,'validation',0);h.update(mk.numpy().tobytes())
                ij=mk.triu(1).nonzero().T
                g=builder(fc,mk,tables[a['subject_key'][0],len(fc)],None)
                y=model(g.cuda(),ij.cuda()).double()
                targets=torch.stack([other[tuple(ij)] for other in (fc,v2['fc'])]).cuda().double()
                z[i,j]=(targets-y).square().mean(1).cpu().numpy()
    finally:
        for handle in handles:handle.remove()
    att=np.array(stats);assert att.shape==(len(model.encoder.layers),360,2) and np.isfinite(att).all()
    assert h.hexdigest()==CONTEXT['validation_mask_sha256'] and np.isfinite(z).all()
    if ep in (5,10):np.save(dest/f'e{ep:02}.private.npy',z)
    den=np.load(V1/'hcp_errors.private.npy')[:,:,0,:]
    return (100*(1-z.mean((0,1))/den.mean((0,1)))).tolist(),att.mean(1).tolist()

@torch.inference_mode()
def internal(model,val,seen):
    masks=worker.masks()
    refs=worker.read(Path('private/v2_baselines.private.json'))
    refs.update(worker.read(DATA/'new_baselines.private.json'))
    groups=defaultdict(lambda:defaultdict(list))
    with np.load(DATA/'new_masks.private.npz',allow_pickle=False) as new:
        for r in val:
            ds,pid=r['dataset'],r['id']
            for a,fc,xyz in views(r,DATA,seen):
                cell=ds+'/'+a
                mk=torch.from_numpy(new[pid] if ds=='ADNI2' and a==ATLAS else masks[ds,pid,a])
                ij=mk.triu(1).nonzero().T
                g=prepare(fc,mk,xyz,arm_matrices(cell,model.arm),model.arm)
                y=model(g.cuda(),ij.cuda()).cpu().double()
                mse=(y-fc[tuple(ij)].double()).square().mean().item()
                den,pca=refs['|'.join([ds,pid,a])]
                tags=['all','HCP' if ds.startswith('HCP-') else 'non-HCP',cell,'coverage_ge75' if coverage(cell)>=.75 else 'coverage_lt75']
                tags.append('coverage_ge95' if coverage(cell)>=.95 else 'coverage_lt95')
                for tag in tags:groups[tag][ds,pid].append([mse,den])
    out={}
    for tag,people in groups.items():
        m,b=np.mean([np.mean(items,axis=0) for items in people.values()],axis=0)
        out[tag]=dict(n=len(people),views=sum(map(len,people.values())),MSE=m,E=100*(1-m/b))
    assert out['all']['n']==217 and out['all']['views']==672
    for k in ('coverage_ge75','coverage_lt75','coverage_ge95','coverage_lt95'):
        out.setdefault(k,dict(n=0,views=0,MSE=None,E=None))
    return out

def main(arm):
    if not all('file' in item for item in INDEX.values()):raise RuntimeError('unresolved geometry')
    from radius_gate import verified_release
    gate=verified_release()
    rows=worker.read(DATA/'index.private.json');train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    assert (len(train),len(val))==(4113,217) and worker.sha(DATA/'receipt.json')=='b235353236478c2ca53512ed0270cd663998273ee772c5923945abdb12aaf7b4'
    receipt=worker.read(DATA/'receipt.json')
    for name,h in receipt['files'].items():assert worker.sha(DATA/name)==h
    assert worker.sha(Path('private/v2_baselines.private.json'))==receipt['parent_validation_denominators']
    for name,key in [('validation_masks.bin','parent_mask_file'),('validation_masks_index.json','parent_mask_index')]:
        assert worker.sha(Path('private')/name)==receipt[key]
    worker.configure_gpu()
    c=config('C0');model=Model(c,arm).cuda();opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=.01)
    dest=RUN/arm;dest.mkdir(exist_ok=False)
    cache=worker.dev_data();tables=worker.coordinates(worker.T10);seen=set()
    count=sum(p.numel() for p in model.parameters())
    hist=[];flags={};best=None;bind=[gate,arm]
    for ep in range(1,11):
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(11+ep)).tolist()
        start=time.monotonic();mon=worker.Monitor();model.train()
        with (dest/f'steps_{ep:02}.jsonl').open('x') as stream:
            for pos,idx in enumerate(order,1):
                r=train[idx];t=(ep-1)*len(train)+pos
                res=update(model,opt,r,list(views(r,DATA,seen)),ep,t,c['lr'])
                if res['event']:flags.setdefault(res['event'],t)
                if pos%50==0 or pos==len(order) or res['event']:
                    stream.write(json.dumps(dict(epoch=ep,step=t,**res))+'\n');stream.flush()
        model.eval();hr,att=hcp(model,cache,tables,ep,dest)
        vr=internal(model,val,seen) if ep%5==0 else None
        if hist and hist[-1]['REST2']-hr[1]>5:flags.setdefault('drop_gt5',ep)
        if ep==10 and hr[1]<21.76:flags['last_below_PCA']=True
        improved=vr and (best is None or vr['all']['MSE']<best)
        if improved:best=vr['all']['MSE']
        hist.append(dict(epoch=ep,REST1=hr[0],REST2=hr[1],attention_entropy_and_p95=att,v21=vr,epoch_seconds=time.monotonic()-start,telemetry=mon.finish(),reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
        worker.save_state(dest/'last.pt',model,opt,c,t,hist,flags,best,bind)
        for target in ([f'epoch_{ep:03}.pt'] if ep%5==0 else [])+(['best.pt'] if improved else []):
            tmp=dest/(target+'.tmp');shutil.copyfile(dest/'last.pt',tmp);tmp.replace(dest/target)
        worker.atomic_json(RUN/'aggregate'/(arm+'_epochs.json'),dict(parameters=count,history=hist,flags=flags))
if __name__=='__main__':main(sys.argv[1])
