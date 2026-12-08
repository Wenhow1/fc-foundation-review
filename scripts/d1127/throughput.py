"""Bounded E2 throughput comparison, no checkpoints or validation state."""
import json,os,sys,time,subprocess
from pathlib import Path
import numpy as np
import torch
import screen as s
from updates import pack_losses,learning_rate
from v2_pretrain_preflight import edge_mask,seed_for

def configure_packed_input(model):
    branch = model.encoder.input
    def forward(x):
        return torch.cat((branch.statistics(x[:, :-3]), branch.position(x[:, -3:])), dim=1)
    branch.forward = forward


def check_packed():
    torch.set_num_threads(1)
    cfg = s.config('E2')
    model = s.ScreenModel(cfg).eval()
    s.configure_encoder(model.encoder, qk_norm=True)
    configure_packed_input(model)
    cell = next(iter(s.e.index('base')))
    n = len(s.e.membership(cell, 'Yeo7_strict', False))
    pack, expected = [], []
    with torch.no_grad():
        for seed in (11, 12):
            fc = torch.rand(n, n) * 2 - 1
            fc = (fc + fc.T) / 2
            mask = edge_mask(fc, .5, seed)
            ij = mask.triu(1).nonzero().T[:, :32]
            g = s.graph(cfg, cell, fc, mask, torch.randn(n, 3))
            target = fc[tuple(ij)]
            expected.append((model(g, ij) - target).square().mean())
            pack.append((g.fine, ij, target, 1))
        actual = pack_losses(model.encoder, pack, 'cpu')
        torch.testing.assert_close(torch.stack(actual), torch.stack(expected), rtol=1e-5, atol=1e-6)
    print('Packed E2 and individual graph losses agree', flush=True)


def run(bs,workers,rank,folder):
    torch.set_num_threads(1);s.e.configure()
    total=torch.cuda.get_device_properties(0).total_memory
    budget=(total/2**20-2048)/workers-768
    torch.cuda.set_per_process_memory_fraction(budget*2**20/total)
    tr,_,_,_=s.e.data();cfg=s.config('E2')
    m=s.ScreenModel(cfg);s.configure_encoder(m.encoder,qk_norm=True);m.cuda()
    if bs>1:configure_packed_input(m)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=.01)
    order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(12)).tolist()
    seen=set();read_sec=0;obs=0
    (folder/f'ready-{rank}').touch()
    while len(list(folder.glob('ready-*')))<workers:time.sleep(.1)
    torch.cuda.synchronize();start=time.monotonic()
    for step in range(200):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=learning_rate(step+1,cfg['lr'],1668,20*len(tr),True)
        pack=[];nodes=0
        def backward():
            losses=pack_losses(m.encoder,pack,'cuda')
            sum(loss/(bs*sample[-1]) for loss,sample in zip(losses,pack)).backward()
        for idx in order[bs*step:bs*(step+1)]:
            person=tr[idx]
            t=time.monotonic();views=list(s.e.w.views(person,s.e.DATA,seen));read_sec+=time.monotonic()-t
            for atlas,fc,xyz in views:
                mask=edge_mask(fc,.5,seed_for(11,[person['dataset'],person['id']],atlas,'train',1))
                ij=mask.triu(1).nonzero().T
                g=s.graph(cfg,person['dataset']+'/'+atlas,fc,mask,xyz)
                if bs==1:
                    pred=m(g.to('cuda'),ij.cuda())
                    ((pred-fc[tuple(ij)].cuda()).square().mean()/len(views)).backward()
                else:
                    if pack and nodes+len(fc)>500:backward();pack=[];nodes=0
                    pack.append((g.fine,ij,fc[tuple(ij)],len(views)));nodes+=len(fc)
        if pack:backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step%25==0:obs=max(obs,s.e.w.process_mib())
    torch.cuda.synchronize();sec=time.monotonic()-start
    result=dict(people=200*bs,updates=200,seconds=sec,seconds_per_person=sec/(200*bs),view_loading_seconds=read_sec,
                loader_fraction=read_sec/sec,observed_process_MiB=obs,allocator_peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    s.e.dump(folder/f'worker-{rank}.json',result)

if __name__=='__main__':
    root=s.BASE/'d1127/throughput'
    if sys.argv[1:]==['check']:
        check_packed()
    elif len(sys.argv)==4:
        bs,w,i=map(int,sys.argv[1:]);run(bs,w,i,root/f'{bs}-{w}')
    else:
        for w in (1,2):
            for bs in (1,2,4):
                d=root/f'{bs}-{w}';d.mkdir(parents=True,exist_ok=True)
                if all((d/f'worker-{i}.json').exists() for i in range(w)):continue
                for p in d.glob('ready-*'):p.unlink()
                jobs=[subprocess.Popen([sys.executable,__file__,str(bs),str(w),str(i)]) for i in range(w)]
                try:
                    while any(p.poll() is None for p in jobs):
                        if any(p.poll() not in (None,0) for p in jobs):raise RuntimeError('throughput worker failed')
                        time.sleep(1)
                    assert all(p.returncode==0 for p in jobs)
                finally:
                    for p in jobs:
                        if p.poll() is None:p.terminate()
