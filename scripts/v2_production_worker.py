"""Task 18 seed worker and private, read-only epoch-20 reference probe."""
import collections, datetime, fcntl, hashlib, math, os, random, sys, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import gps_capacity_run as old
from gps_stability_run import evaluate,cfg
from fcfoundation.training import atomic_checkpoint,digest,data_digest
from v2_pretrain_preflight import (T10,V1,H,ensure,root,plan,mask,init,digest_model,read,sha,atomic_json,
                                    configure_gpu,prepare_graph,predict,dev_data,CONTEXT,process_mib)
from v2_production_baselines import masks
from gps_capacity_run import coordinates
SIZES=[116,416,246,379,349]
def now():return datetime.datetime.now().astimezone().isoformat()
def load(r,seen):
    p=(root/r['cache']).resolve();assert p.is_relative_to(root/'people')
    if p not in seen:
        assert sha(p)==r['sha256'];seen.add(p)
    with np.load(p,allow_pickle=False) as z:
        for a in r['atlases']:
            fc=torch.from_numpy(z['fc_'+a]);xyz=torch.from_numpy(z['xyz_'+a]);assert z['valid_'+a].all() and xyz.shape==(len(fc),3)
            yield a,fc,xyz
def paired(z,t,b):
    assert z.shape==t.shape==b.shape==(72,5,2)
    ix=np.random.default_rng(11).integers(72,size=(10000,72));out={}
    for k,tag in enumerate(['overall']+list(map(str,SIZES))):
        zz,tt,bb=[v.mean(1) if k==0 else v[:,k-1] for v in (z,t,b)]
        den=bb.mean(0);boot=100*(tt-zz)[ix].mean(1)/bb[ix].mean(1)
        out[tag]=dict(v2_E=(100*(1-zz.mean(0)/den)).tolist(),task10_E=(100*(1-tt.mean(0)/den)).tolist(),delta_pp=(100*(tt-zz).mean(0)/den).tolist(),CI95=np.quantile(boot,[.025,.975],axis=0).T.tolist())
    return out
def hcp(m,cache,tables,seed,t,compare,d,base):
    sub=d/f'hcp_{t}';sub.mkdir(exist_ok=True)
    # evaluate(...,10,...) persists raw paired errors in THIS event's own directory.
    r=evaluate(m,cache,tables,10 if compare else 0,sub)
    if compare:
        z=np.load(sub/'e10.private.npy');rr=T10/'jobs'/f'S2_{seed}'
        target=np.load(rr/f'e{compare}.private.npy')
        matched=paired(z,target,base)
        np.testing.assert_allclose(matched['overall']['task10_E'],read(rr/'epochs.json')[compare-1]['E'],atol=1e-8)
        np.testing.assert_allclose(matched['overall']['v2_E'],r['E'],atol=1e-8)
        atomic_json(sub/'paired.json',dict(seed=seed,updates=t,task10_epoch=compare,results=matched))
    return r
@torch.inference_mode()
def v2val(m,rows,ms,ref,seen,d,ep):
    m.eval();groups=collections.defaultdict(lambda:collections.defaultdict(list));records=[]
    for r in rows:
        ds=r['dataset'];pid=(ds,r['id'])
        for a,fc,xyz in load(r,seen):
            mk=torch.from_numpy(ms[ds,r['id'],a]);ij=mk.triu(1).nonzero().T
            y=predict(m,prepare_graph(fc,mk,{'true':xyz},'A2').cuda(),ij.cuda()).double()
            mse=float((y-fc[tuple(ij)].cuda().double()).square().mean());den=ref['|'.join([ds,r['id'],a])][0]
            assert np.isfinite(mse) and np.isfinite(den)
            for tag in ['overall','dataset/'+ds,'atlas/'+a,'cell/'+ds+'/'+a]:groups[tag][pid].append((mse,den))
            records.append(mse)
    assert len(records)==661;np.save(d/f'v2_{ep}.private.npy',records)
    res={}
    for k,gg in groups.items():
        mse,den=np.mean([np.mean(v,axis=0) for v in gg.values()],axis=0)
        res[k]=dict(people=len(gg),views=sum(map(len,gg.values())),MSE=mse,baseline_MSE=den,E=100*(1-mse/den) if den>0 else None)
    return res
def state(m,opt,seed,ep,pos,t,hist,best,frozen):
    return dict(seed=seed,epoch=ep,step=pos,updates=t,model=m.state_dict(),optimizer=opt.state_dict(),history=hist,best=best,
       frozen=frozen,order_seed=11+ep,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
def train(seed,d):
    receipt=read(Path('cpu_receipt.json'));assert sha(plan)==receipt['protocol_sha256']
    frozen=[H,receipt['v2_mask_sha256'],receipt['hcp72_sha256'],sha(Path('cpu_receipt.json'))]
    rows=ensure();train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    ms=masks();ref=read(Path('private/v2_baselines.private.json'));seen=set()
    cache=dev_data();tables=coordinates(T10);assert cache['split_sha256']==CONTEXT['cache_split_sha256']
    for k,tag in [('validation','validation_data_sha256'),('second','validation_rest2_sha256')]:assert data_digest(cache[k])==CONTEXT[tag]
    assert [len(v['fc']) for v in cache['validation'][0]['views']]==SIZES
    assert sha(V1/'hcp_errors.private.npy')==read(V1/'hcp_result.json')['errors_sha256']
    base=np.load(V1/'hcp_errors.private.npy')[:,:,0,:]
    configure_gpu();m,opt=init(seed,'cuda')
    assert digest_model(m)==receipt['initial_state_sha256'][str(seed)]
    hist=[];best=float('inf');t=0
    if (d/'last.pt').exists(): # manual recovery only; no automatic retries
        ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert ck['frozen']==frozen and ck['seed']==seed and ck['step']==4113
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);hist=ck['history'];t=ck['updates'];best=ck['best']
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    atomic_json(d/'device.json',dict(seed=seed,uuid=os.environ['CUDA_VISIBLE_DEVICES'],gpu=torch.cuda.get_device_name(),started=now(),pid=os.getpid()))
    for ep in range(len(hist)+1,21):
        start=time.monotonic();order=torch.randperm(len(train),generator=torch.Generator().manual_seed(11+ep)).tolist();hh=hashlib.sha256();m.train()
        logs=[];early=[];process_peak=0
        for pos,i in enumerate(order,1):
            t+=1;r=train[i];expected=.0005*(t-1)/1667 if t<=1668 else .0005
            lr=.0005*min(1.,(t-1)/1667);opt.param_groups[0]['lr']=lr
            assert math.isclose(opt.param_groups[0]['lr'],expected,abs_tol=1e-16,rel_tol=0)
            opt.zero_grad(set_to_none=True);ls=[]
            for a,fc,xyz in load(r,seen):
                mk=mask(r,a,fc,ep);hh.update(mk.numpy().tobytes());ij=mk.triu(1).nonzero().T
                y=predict(m,prepare_graph(fc,mk,{'true':xyz},'A2').cuda(),ij.cuda())
                l=(y-fc[tuple(ij)].cuda()).square().mean()
                ls.append(l.item());assert math.isfinite(ls[-1]),f'nonfinite loss at {t}'
                (l/len(r['atlases'])).backward()
            norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True));opt.step()
            record=dict(step=t,lr=lr,loss=float(np.mean(ls)),grad_norm=norm)
            if t<=200:
                assert not early or lr>early[-1]['lr']
                assert all(p.isfinite().all() for p in m.parameters())
                early.append(dict(**record,view_losses=ls))
                if t==200:atomic_json(d/'first200.json',early)
            if pos%50==0 or pos==4113:
                process_peak=max(process_peak,process_mib());logs.append(record);atomic_json(d/f'steps_{ep:02}.json',logs)
            if t in (16680,33360):
                atomic_checkpoint(d/f'update_{t}.pt',state(m,opt,seed,ep,pos,t,hist,best,frozen))
                hcp(m,cache,tables,seed,t,10 if t==16680 else 20,d,base);m.train()
        assert t==ep*4113
        hr=hcp(m,cache,tables,seed,t,ep if ep in (10,20) else None,d,base)
        vr=v2val(m,val,ms,ref,seen,d,ep);b=vr['overall']['MSE'];improved=b<best;best=min(best,b)
        process_peak=max(process_peak,process_mib())
        hist.append(dict(epoch=ep,updates=t,order_hash=digest(order),mask_hash=hh.hexdigest(),hcp=hr,v2=vr,seconds=time.monotonic()-start,
                         process_sample_peak_MiB=process_peak,reserved_peak_MiB=torch.cuda.max_memory_reserved()/2**20,ended=now()))
        ck=state(m,opt,seed,ep,pos,t,hist,best,frozen)
        if improved:atomic_checkpoint(d/'best.pt',ck)
        if ep%5==0:atomic_checkpoint(d/f'epoch_{ep:03}.pt',ck)
        atomic_checkpoint(d/'last.pt',ck);atomic_json(d/'epochs.json',hist)
def probe(seed,d):
    out=d/'probe20';out.mkdir(exist_ok=True);ck=torch.load(d/'epoch_020.pt',map_location='cpu',weights_only=False)
    assert ck['seed']==seed and ck['updates']==82260
    def get(c,unused,arm):
        m=old.make_model(c,arm);m.load_state_dict(ck['model']);return m.eval().requires_grad_(False)
    with patch.object(old,'model_at',get):old.probe(cfg('S2',seed),out)
if __name__=='__main__':
    action=sys.argv[1];seed=int(sys.argv[2]);assert seed in (11,12,13) and action in ('train','probe')
    d=Path('runs')/f's{seed}';d.mkdir(exist_ok=True,parents=True)
    with (d/f'{action}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (d/'failed.json').exists()
        try:(train if action=='train' else probe)(seed,d)
        except BaseException as e:
            atomic_json(d/'failed.json',dict(seed=seed,stage=action,when=now(),error=repr(e)));raise
