"""Fit only the two unseen-atlas profiles using training participants."""
from pathlib import Path
import os,sys
from unittest.mock import patch
import torch
import extension as x
from extension import s
import held_panels
def run(test=False):
    e=s.e
    d=s.BASE/'E12'; folder=d/'adapt'
    folder.mkdir(exist_ok=True)
    device='cpu' if test else 'cuda'
    if not test:
        e.configure()
        torch.cuda.set_per_process_memory_fraction((int(os.environ['CAP_MIB'])-640)*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(1)
    torch.manual_seed(11)
    tr,val,cache,tables=e.data()
    key=lambda r:(r['dataset'],r['id'])
    assert set(map(key,tr)).isdisjoint(map(key,val))
    people=[r for r in tr if x.HELD.intersection(r['atlases'])]
    c=x.config('E12');m=x.model(c);s.configure_encoder(m.encoder,qk_norm=True)
    ck=torch.load(d/('smoke/epoch_002.pt' if test else 'train/epoch_020.pt'),map_location='cpu',weights_only=False)
    assert ck['config']==c
    m.load_state_dict(ck['model']);del ck
    m.to(device).eval().requires_grad_(False)
    params=[m.profiles[a].weight.requires_grad_(True) for a in sorted(x.HELD)]
    assert all(torch.count_nonzero(w)==0 for w in params)
    opt=torch.optim.AdamW(params,lr=2.5e-4,weight_decay=.01)
    last=folder/'latest.pt';start=1
    if not test and last.exists():
        saved=torch.load(last,map_location=device,weights_only=False)
        for w,v in zip(params,saved['weights']):w.data.copy_(v)
        opt.load_state_dict(saved['optimizer']);start=saved['epoch']+1
    seen=set()
    for ep in range(start,2 if test else 5):
        order=torch.randperm(len(people),generator=torch.Generator().manual_seed(11+ep)).tolist()
        tested=set()
        for i in order:
            r=people[i];row={k:v for k,v in r.items() if k!='additional'}
            row['atlases']=[a for a in r['atlases'] if a in x.HELD]
            for a,fc,xyz in e.w.views(row,e.DATA,seen):
                assert a in x.HELD
                if test and a in tested:continue
                mk=s.grid.edge_mask(fc,.5,s.grid.seed_for(11,[r['dataset'],r['id']],a,'train',ep))
                ix=mk.triu(1).nonzero().T
                g=x.graph(c,r['dataset']+'/'+a,fc,mk,xyz,adapted=True)
                opt.zero_grad(set_to_none=True)
                loss=(m(g.to(device),ix.to(device))-fc[tuple(ix)].to(device)).square().mean()
                loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step()
                tested.add(a)
            if test and tested==x.HELD:break
        assert tested==x.HELD and all(torch.count_nonzero(w)>0 for w in params)
        if not test:
            tmp=last.with_suffix('.tmp');torch.save(dict(weights=[w.detach() for w in params],optimizer=opt.state_dict(),epoch=ep),tmp);tmp.replace(last)
    if test:return
    with patch.object(e,'graph',lambda *args:x.graph(*args,adapted=True)):
        h,v=e.evaluate(m,c,20,folder,cache,tables,val,seen,True)
    hist=e.read(d/'train/epochs.json')['history'][-1]
    panels=held_panels.held(20,extra={'off':d/'train/e20','adapted':folder})
    result={k:{a:p['scores'][a] for a in ('off','adapted','holdV4')} for k,p in panels.items()}
    result['all_off']=[*hist['hcp']['E'],hist['v21']['all']['E']]
    result['all_adapted']=[*h['E'],v['all']['E']]
    past=e.read(held_panels.ROOT/'holdV4/train/V4_11/epochs.json')['history'][-1]
    result['all_holdV4']=[*past['hcp']['E'],past['v21']['all']['E']]
    e.dump(d/'adapted_results.json',result)
if __name__=='__main__':run('--test' in sys.argv)
