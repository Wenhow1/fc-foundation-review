"""Inference only, from the original capacity sweep directory. No parameter updates."""
import json, math, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from gps_capacity_run import (coordinates, dev_data, configure_gpu, make_model, make_mask,
                              prepare_graph, predict, read, sha, V1)

@torch.inference_mode()
def main(out):
    torch.set_num_threads(1)
    configure_gpu()
    data=dev_data()
    val,second=data['validation'],data['second']
    assert len(val)==len(second)==72
    tables=coordinates(Path('.'))
    ref=V1/'hcp_errors.private.npy'
    assert sha(ref)==read(V1/'hcp_result.json')['errors_sha256']
    base=np.load(ref)[:,:,0,:].mean(1)
    rng=np.random.default_rng(11)
    ix=rng.integers(72,size=(10000,72))
    res={}; models={}; att=defaultdict(list); err={}; flags={}
    def observe(layerkey):
        def hook(module,args,kwargs):
            # Same Q, K, V, padding mask and parameters as the real call, no output modification.
            kw=dict(kwargs,need_weights=True,average_attn_weights=False)
            _,p=module.forward(*args,**kw)
            assert p.shape[0]==1 and p.shape[-1]==p.shape[-2] and torch.isfinite(p).all()
            p=p[0]; top=p.amax(-1)
            h=-(p*p.clamp_min(1e-38).log()).sum(-1)/math.log(p.shape[-1])
            att[layerkey].append(torch.stack([h.mean(-1),top.mean(-1),(h>=.99).float().mean(-1),
                                               (top>=.95).float().mean(-1)],1).cpu().numpy())
        return hook
    for seed in (11,12,13):
        d=Path('jobs')/f'L3_W256_H8_s{seed}'; c=read(d/'config.json'); s=str(seed)
        res[s]={'checkpoints':{},'position':{},'scores':{},'attention':{}}
        for ep in (5,10):
            path=d/f'epoch_{ep:03}.pt';ck=torch.load(path,map_location='cpu',weights_only=False)
            assert ck['config']==c and len(ck['history'])==ep and ck['gate']==read(Path('published.json'))
            m=make_model(c,'A2');w0=m.input.position.weight.clone()
            m.load_state_dict(ck['model'])
            res[s]['checkpoints'][ep]={'sha256':sha(path),'optimizer_lr':[g['lr'] for g in ck['optimizer']['param_groups']],
                         'history_keys':sorted(ck['history'][-1])}
            w=m.input.position.weight
            res[s]['position'][ep]=dict(weight=float(w.norm()),bias=float(m.input.position.bias.norm()),change_since_init=float((w-w0).norm()))
            models[seed,ep]=m.eval().requires_grad_(False).cuda()
        for mode in ('5-true','10-true','10-shuffle','10-zero'):
            err[seed,mode]=np.zeros((72,5,2))
    for i,(r,r2) in enumerate(zip(val,second)):
        assert r['subject_key']==r2['subject_key'] and len(r['views'])==len(r2['views'])==5
        for j,(v,v2) in enumerate(zip(r['views'],r2['views'])):
            assert v['atlas_id']==v2['atlas_id']
            fc=v['fc']; mask=make_mask(r,v,'validation',0);ij=mask.triu(1).nonzero().T
            t=torch.stack([x[tuple(ij)] for x in (fc,v2['fc'])]).cuda().double()
            tab=tables[r['subject_key'][0],len(fc)]
            g=prepare_graph(fc,mask,tab,'A2').to('cuda');pairs=ij.cuda()
            for seed in (11,12,13):
                for ep,mode in ((5,'true'),(10,'true'),(10,'shuffle'),(10,'zero')):
                    g.x[:,5:]=(torch.zeros_like(tab['true']) if mode=='zero' else tab[mode]).to('cuda')
                    m=models[seed,ep];hooks=[]
                    if ep==10 and mode=='true':
                        hooks=[l.attn.register_forward_pre_hook(observe((seed,k)),with_kwargs=True) for k,l in enumerate(m.layers)]
                    y=predict(m,g,pairs).double()
                    for hook in hooks: hook.remove()
                    err[seed,f'{ep}-{mode}'][i,j]=(t-y).square().mean(1).cpu().numpy()
        if (i+1)%12==0:print(i+1,flush=True)
    for seed in (11,12,13):
        s=str(seed);rr=res[s];true=err[seed,'10-true']
        archived=np.load(Path('jobs')/f'L3_W256_H8_s{seed}'/'errors.private.npy')
        rr['max_abs_archived_mse_diff']=float(np.abs(true-archived).max())
        np.testing.assert_allclose(true,archived,atol=1e-6,rtol=1e-5)
        for mode in ('5-true','10-true','10-shuffle','10-zero'):
            z=err[seed,mode].mean(1); gap=z-true.mean(1)
            def pct(a):return 100*a.mean(0)/base.mean(0)
            b=100*gap[ix].mean(1)/base[ix].mean(1)
            rr['scores'][mode]=dict(E=(100-pct(z)).tolist(),mse=z.mean(0).tolist(),true10_minus_E=pct(gap).tolist(),
                                  interval=np.quantile(b,[.025,.975],axis=0).T.tolist())
        for k in range(3):
            a=np.array(att[seed,k]);assert a.shape==(360,8,4)
            rr['attention'][k+1]={'mean':a.mean((0,1)).tolist(),'per_head':a.mean(0).tolist()}
    out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
