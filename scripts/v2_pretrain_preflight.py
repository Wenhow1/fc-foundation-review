"""No production training entry point. CPU smoke/freeze; separate gated GPU microbenchmark."""
import hashlib, json, math, os, subprocess, sys, time
from pathlib import Path
from fcfoundation.paths import data_root
from collections import Counter
import numpy as np
import torch
from fcfoundation.training import seed_for,atomic_json,seed_all,data_digest
from fcfoundation.model import edge_mask
from gps_capacity_run import make_model, prepare_graph, predict, dev_data, make_mask, V1, read, sha, process_mib
from gps_baseline_v1 import CONTEXT, configure_gpu
from gps_stability_run import cfg
BASE=data_root();root=(BASE/'coordinate_v2_task17/revision-6ibr87eg').resolve()
T10=BASE/'gps_stability_20261118'
plan=Path('docs/v2_pretrain_plan.md')
H='b8c0ee907de3ae9a2cef63e142be407501fc235498e0443113404e3732a220cd'
V='3c8d3c4a94aa2695825661a7feeb76abf1b86cf6603020e5a02db75d8a32300b'
def ensure():
    assert sha(root/'index.private.json')==H and sha(root/'views.private.tsv')==V
    rec=read(Path('pinned/verification.json'))
    assert rec['index_sha256']==H and rec['manifest_sha256']==V and rec['train_validation_overlap']==0 and all(v==0 for v in rec['holdout_intersections'].values())
    rows=read(root/'index.private.json');assert len(rows)==len(set((r['dataset'],r['id']) for r in rows))==4330
    for split,n,nv in [('train',4113,12573),('validation',217,661)]:
        rr=[r for r in rows if r['split']==split];assert len(rr)==n and sum(len(r['atlases']) for r in rr)==nv
    return rows
def views(r):
    p=(root/r['cache']).resolve();assert p.is_relative_to(root/'people') and sha(p)==r['sha256']
    with np.load(p,allow_pickle=False) as f:
        for a in r['atlases']:
            fc=torch.from_numpy(f['fc_'+a]);xyz=torch.from_numpy(f['xyz_'+a]);valid=f['valid_'+a];n=len(fc)
            assert fc.shape==(n,n) and xyz.shape==(n,3) and valid.shape==(n,) and valid.all() and xyz.isfinite().all() and fc.isfinite().all()
            torch.testing.assert_close(fc,fc.T,atol=1e-5,rtol=0);assert fc.abs().max()<=1.00001
            ref=np.loadtxt(Path('txt')/(r['dataset']+'__'+a+'.txt'));np.testing.assert_allclose(xyz.numpy()*100,ref,atol=.0051,rtol=0)
            yield a,fc,xyz
def mask(r,a,fc,ep,val=False):
    return edge_mask(fc,.5,seed_for(11,[r['dataset'],r['id']],a,'validation' if val else 'train',0 if val else ep))
def selection(rows):
    train=[r for r in rows if r['split']=='train'];missing={(r['dataset'],a) for r in train for a in r['atlases']}
    picked=[]
    for r in sorted(train,key=lambda r:(-len(r['atlases']),hashlib.sha256((r['dataset']+'|'+r['id']).encode()).digest())):
        keys={(r['dataset'],a) for a in r['atlases']}
        if missing&keys:picked.append(r);missing-=keys
    assert not missing
    return picked
def init(seed,device):
    m=make_model(cfg('S2',seed),'A2').to(device);return m,torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01)
def digest_model(m):
    h=hashlib.sha256()
    for k,p in m.state_dict().items():h.update(k.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def step(m,opt,r,vs,device,t):
    m.train();opt.zero_grad(set_to_none=True);lr=.0005*min(1,(t-1)/1667)
    opt.param_groups[0]['lr']=lr; losses={}
    for a,fc,xyz in vs:
        mk=mask(r,a,fc,1);ij=mk.triu(1).nonzero().T
        assert not mk.diagonal().any() and mk.sum()==2*round(len(fc)*(len(fc)-1)/4) and torch.equal(mk,mk.T)
        g=prepare_graph(fc,mk,{'true':xyz},'A2');assert not mk[g.edge_index[0],g.edge_index[1]].any()
        y=predict(m,g.to(device),ij.to(device))
        l=(y-fc[tuple(ij)].to(device)).square().mean();assert l.isfinite().item()
        losses[a]=l.item();(l/len(vs)).backward()
    norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True));opt.step()
    assert all(p.isfinite().all() for p in m.parameters())
    return losses,norm
def cpu():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    rows=ensure();pick=selection(rows);h=hashlib.sha256();parts=[]
    private=Path('private');private.mkdir(exist_ok=True)
    with (private/'validation_masks.bin.tmp').open('wb') as f:
        for r in rows:
            if r['split']!='validation':continue
            for a,fc,xyz in views(r):
                mk=mask(r,a,fc,0,True).numpy();h.update(mk.tobytes())
                packed=np.packbits(mk.ravel(),bitorder='little')
                assert np.array_equal(np.unpackbits(packed,bitorder='little',count=mk.size).reshape(mk.shape),mk)
                parts.append([r['dataset'],r['id'],a,len(fc),f.tell(),packed.size]);f.write(packed.tobytes())
    (private/'validation_masks.bin.tmp').replace(private/'validation_masks.bin')
    assert len(parts)==661;atomic_json(private/'validation_masks_index.json',parts)
    cache=dev_data();assert len(cache['validation'])==len(cache['second'])==72
    hh=hashlib.sha256()
    for person,b in zip(cache['validation'],cache['second']):
        assert person['subject_key']==b['subject_key']
        for v in person['views']:hh.update(make_mask(person,v,'validation',0).numpy().tobytes())
    assert hh.hexdigest()==CONTEXT['validation_mask_sha256']
    for key,tag in [('validation','validation_data_sha256'),('second','validation_rest2_sha256')]:
        assert data_digest(cache[key])==CONTEXT[tag]
    inits={};details=[]
    for s in (11,12,13):
        m,opt=init(s,'cpu');inits[s]=digest_model(m)
        # Exact reproducibility with a separate fresh construction using the task 10 function.
        assert digest_model(make_model(cfg('S2',s),'A2'))==inits[s]
    assert len(set(inits.values()))==3
    m,opt=init(11,'cpu');t=0
    for r in pick:
        vs=list(views(r));before=digest_model(m);t+=1;loss,norm=step(m,opt,r,vs,'cpu',t)
        assert norm>0 and (digest_model(m)==before)==(t==1)
        # Every combination, including the first person's, gets a nonzero-LR update.
        t+=1;before=digest_model(m);loss,norm=step(m,opt,r,vs,'cpu',t)
        assert norm>0 and digest_model(m)!=before
        for a,fc,xyz in vs:details.append(dict(dataset=r['dataset'],atlas=a,nodes=len(fc),loss=loss[a],person_gradient_norm=norm))
    assert len(set((x['dataset'],x['atlas']) for x in details))==25
    info=dict(manifest_commit='673aac77ff034f3a93fe3caff3def5a1d2e2e81a',protocol_sha256=sha(plan),index_sha256=H,manifest_sha256=V,
              train_people=4113,val_people=217,train_views=12573,val_views=661,hcp72_sha256=hh.hexdigest(),v2_mask_sha256=h.hexdigest(),mask_archive_sha256=sha(private/'validation_masks.bin'),mask_index_sha256=sha(private/'validation_masks_index.json'),initial_state_sha256=inits,people_tested=len(pick),updates_discarded=t,views_tested=details)
    atomic_json(Path('cpu_receipt.json'),info);print('CPU smoke passed',len(details),flush=True)
def gpu_check():
    # Must be a task-10 GPU-free window even if NVIDIA currently reports idle.
    for s in ['S1','S2']:
        for seed in (11,12,13):
            d=T10/'jobs'/f'{s}_{seed}';assert len(read(d/'epochs.json'))==20 and (d/'epoch_020.pt').is_file()
    card=os.environ['CUDA_VISIBLE_DEVICES'];assert card.startswith('GPU-')
    out=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    assert any(u.strip()==card and int(f)>=4050 for u,f in (v.split(',') for v in out.splitlines()))
    # Shared admission authorized: foreign compute processes remain untouched.
    from gps_capacity_queue import gpu_state
    free,_,ours=gpu_state(card)
    assert free>=4050 and ours+3200<=10500
    assert Path('cpu_receipt.json').is_file()
def gpu(atlas):
    gpu_check();rows=ensure();configure_gpu();m,opt=init(11,'cuda');r=next(r for r in selection(rows) if atlas in r['atlases'])
    vs=[v for v in views(r) if v[0]==atlas];assert len(vs)==1
    for i in range(1,4):loss,norm=step(m,opt,r,vs,'cuda',i)
    torch.cuda.synchronize()
    atomic_json(Path('gpu_'+atlas+'.json'),dict(atlas=atlas,nodes=len(vs[0][1]),process_sample_MiB=process_mib(),allocator_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,allocator_peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,device=torch.cuda.get_device_name(),updates_discarded=3))
if __name__=='__main__':
    if sys.argv[1:] == ['cpu']:cpu()
    elif len(sys.argv)==3 and sys.argv[1]=='gpu' and sys.argv[2] in ('Glasser379','iPA391','Schaefer416'):gpu(sys.argv[2])
    else:raise ValueError('preflight only')
