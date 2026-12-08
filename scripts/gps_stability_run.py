"""Task 10 workers. Run from a fresh sibling of Task 5's directory."""
import sys, math, hashlib, time
from pathlib import Path
from fcfoundation.paths import data_root
from unittest.mock import patch
import numpy as np
import torch
import gps_capacity_run as old
from gps_baseline_v1 import CONTEXT, data_digest, configure_gpu
from fcfoundation.training import atomic_checkpoint,atomic_json,digest
from gps_capacity_run import coordinates,dev_data,make_model,make_mask,prepare_graph,predict,read,sha,V1
T5=data_root()/'gps_capacity_sweep_20261117'
SEEDS=(11,12,13)
def cfg(setting,seed):
    assert setting in ('S1','S2') and seed in SEEDS
    return dict(arm='A2',width=256,layers=3,heads=8,lr=.001 if setting=='S1' else .0005,seed=seed)
def rate(peak,ep,pos):
    return peak*((pos-1)/1667 if ep==1 else 1)
def inputs():
    cache=dev_data()
    assert cache['split_sha256']==CONTEXT['cache_split_sha256']
    for key,tag,n in [('train','train_data_sha256',1668),('validation','validation_data_sha256',72),('second','validation_rest2_sha256',72)]:
        assert len(cache[key])==n and data_digest(cache[key])==CONTEXT[tag]
    assert read(T5/'choice.json')['id']=='L3_W256_H8_s11'
    assert sha(V1/'hcp_errors.private.npy')==read(V1/'hcp_result.json')['errors_sha256']
    arch=read(Path('task5_aggregate.json'))
    for s in SEEDS:
        d=T5/'jobs'/f'L3_W256_H8_s{s}';assert read(d/'score.json')==arch['runs'][d.name]['score']
        for ep in (5,10):
            assert sha(d/f'epoch_{ep:03}.pt')==read(Path('seed_audit.json'))[str(s)]['checkpoints'][str(ep)]['sha256']
        err=np.load(d/'errors.private.npy');base=np.load(V1/'hcp_errors.private.npy')[:,:,0,:]
        np.testing.assert_allclose(100*(1-err.mean((0,1))/base.mean((0,1))),read(d/'score.json')['overall']['E'])
    coords=coordinates(Path('.'));assert len(coords)==10
    atomic_json('inputs.json',{'context':CONTEXT,'protocol_sha256':sha(Path('protocol.md')),'verified_sizes':[1668,72,72]})

@torch.inference_mode()
def evaluate(m,cache,tables,ep,d):
    m.eval();z=np.empty((72,5,2));stats=[[] for _ in m.layers];h=hashlib.sha256()
    def capture(k):
        def hook(module,args,kw):
            _,p=module.forward(*args,**dict(kw,need_weights=True,average_attn_weights=False))
            assert p.shape[0]==1 and p.shape[-1]==p.shape[-2]
            entropy=-(p*p.clamp_min(1e-38).log()).sum(-1).mean()/math.log(p.shape[-1])
            stats[k].append(torch.stack([entropy,(p.amax(-1)>=.95).float().mean()]).cpu().numpy())
        return hook
    handles=[layer.attn.register_forward_pre_hook(capture(k),with_kwargs=True) for k,layer in enumerate(m.layers)]
    try:
        for i,(a,b) in enumerate(zip(cache['validation'],cache['second'])):
            assert a['subject_key']==b['subject_key'] and len(a['views'])==len(b['views'])==5
            for j,(v,v2) in enumerate(zip(a['views'],b['views'])):
                assert v['atlas_id']==v2['atlas_id']
                fc=v['fc'];mask=make_mask(a,v,'validation',0);h.update(mask.numpy().tobytes())
                ij=mask.triu(1).nonzero().T
                g=prepare_graph(fc,mask,tables[a['subject_key'][0],len(fc)],'A2')
                y=predict(m,g.cuda(),ij.cuda()).double()
                t=torch.stack([x[tuple(ij)] for x in (fc,v2['fc'])]).cuda().double()
                z[i,j]=(t-y).square().mean(1).cpu().numpy()
    finally:
        for handle in handles:handle.remove()
    assert h.hexdigest()==CONTEXT['validation_mask_sha256']
    st=np.array(stats); assert st.shape==(len(m.layers),360,2) and np.isfinite(st).all() and np.isfinite(z).all()
    if ep in (10,20):np.save(d/f'e{ep}.private.npy',z)
    base=np.load(V1/'hcp_errors.private.npy')[:,:,0,:]
    return {'E':(100*(1-z.mean((0,1))/base.mean((0,1)))).tolist(),'attention_entropy_and_p95':st.mean(1).tolist()}
def train(setting,s):
    d=Path(f'jobs/{setting}_{s}');d.mkdir(parents=True,exist_ok=True);c=cfg(setting,s)
    assert read(Path('inputs.json'))['protocol_sha256']==sha(Path('protocol.md'))
    atomic_json(d/'config.json',c); configure_gpu();m=make_model(c,'A2').cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01)
    cache=dev_data();tables=coordinates(Path('.'))
    _,orig=old.published();hist=[];last=d/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);assert ck['config']==c
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);hist=ck['history']
    for ep in range(len(hist)+1,21):
        start=time.monotonic();m.train();order=torch.randperm(1668,generator=torch.Generator().manual_seed(11+ep)).tolist()
        masks=hashlib.sha256();window=[];logs=[]
        for pos,i in enumerate(order,1):
            lr=rate(c['lr'],ep,pos);opt.param_groups[0]['lr']=lr
            a=cache['train'][i];opt.zero_grad(set_to_none=True);loss_sum=0.
            for v in a['views']:
                fc=v['fc'];mask=make_mask(a,v,'train',ep);masks.update(mask.numpy().tobytes());ij=mask.triu(1).nonzero().T
                g=prepare_graph(fc,mask,tables[a['subject_key'][0],len(fc)],'A2')
                loss=(predict(m,g.cuda(),ij.cuda())-fc[tuple(ij)].cuda()).square().mean()/5
                loss_sum+=loss.item();loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
            assert math.isfinite(loss_sum);opt.step();window.append((loss_sum,norm,lr))
            if pos%50==0 or pos==1668:
                logs.append({'step':pos,'loss':loss_sum,'grad_norm_preclip':norm,'lr':lr,'window_mean':np.mean(window,axis=0).tolist()})
                atomic_json(d/f'steps_{ep:02}.json',logs);window=[]
        trace={'epoch':ep,'updates':1668,'order':digest(order),'mask':masks.hexdigest()}
        if ep<=10:assert trace==orig['common_epoch_trace'][ep-1]
        assert all(p.isfinite().all() for p in m.parameters())
        scores=evaluate(m,cache,tables,ep,d);hist.append(dict(**trace,**scores,seconds=time.monotonic()-start))
        ck={'model':m.state_dict(),'optimizer':opt.state_dict(),'config':c,'history':hist}
        if ep%5==0:atomic_checkpoint(d/f'epoch_{ep:03}.pt',ck)
        atomic_checkpoint(last,ck);atomic_json(d/'epochs.json',hist);print(ep,scores,flush=True)

def guarded_train(setting,s):
    # An extra live slot may start a queued run before the original scheduler polls.
    # All newly admitted workers share this lock, regardless of their launch path.
    import fcntl, os
    d=Path(f'jobs/{setting}_{s}');d.mkdir(parents=True,exist_ok=True)
    with (d/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (d/'failed.json').exists():raise RuntimeError(f'{d}: earlier worker failed')
        if (d/'epochs.json').exists() and len(read(d/'epochs.json'))==20:return
        try:
            train(setting,s)
        except BaseException as exc:
            atomic_json(d/'failed.json',dict(error=repr(exc),pid=os.getpid()))
            raise

def probe(setting,s,ep):
    d=Path(f'jobs/{setting}_{s}');c=cfg(setting,s);out=d/f'probe_{ep}';out.mkdir(exist_ok=True)
    if (out/'abide.json').exists():return
    def load(config,unused,arm):
        ck=torch.load(d/f'epoch_{ep:03}.pt',map_location='cpu',weights_only=False)
        assert ck['config']==config and len(ck['history'])==ep and arm=='A2'
        m=make_model(config,arm);m.load_state_dict(ck['model']);return m.eval().requires_grad_(False)
    with patch.object(old,'model_at',load):old.probe(c,out)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='inputs':inputs()
    elif mode=='train':guarded_train(sys.argv[2],int(sys.argv[3]))
    elif mode=='probe':probe(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    else:raise ValueError(mode)
