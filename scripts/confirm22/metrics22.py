"""HCP and v2.1 evaluation. Raw participant errors stay on the data disk."""
import collections
import math
import numpy as np
import torch
import torch.nn.functional as F
from gps_stability_run import evaluate
from worker import DATA,ATLAS,views,masks,read,prepare_graph,predict
from pathlib import Path


@torch.inference_mode()
def hcp_eval(model,cache,tables,epoch,dest):
    # PyG uses unpadded, single-graph self attention here. Combine head moments by pair count.
    moments=[[] for _ in model.layers]
    def watch(layer):
        def hook(m,args,kwargs):
            x=args[0]; assert x.shape[0]==1 and m.batch_first and m._qkv_same_embed_dim
            heads=m.num_heads;head_dim=m.embed_dim//heads
            q,k,_=F.linear(x,m.in_proj_weight,m.in_proj_bias).chunk(3,dim=-1)
            q,k=[u[0].reshape(-1,heads,head_dim).transpose(0,1) for u in (q,k)]
            score=(q@k.transpose(-1,-2))/math.sqrt(head_dim)
            flat=score.flatten(1)
            var,mean=torch.var_mean(flat,dim=1,unbiased=False)
            moments[layer].append((flat.shape[1],torch.stack([mean,var,flat.amax(1)]).cpu().double().numpy()))
        return hook
    handles=[l.attn.register_forward_pre_hook(watch(i),with_kwargs=True) for i,l in enumerate(model.layers)]
    try:
        # The original evaluator writes paired errors on epoch 10/20. Use its same saving path for epoch 15.
        out=evaluate(model,cache,tables,10 if epoch==15 else epoch,dest)
        if epoch==15:(dest/'e10.private.npy').rename(dest/'e15.private.npy')
    finally:
        for h in handles:h.remove()
    summary=[]
    for obs in moments:
        assert len(obs)==360
        n=sum(n for n,_ in obs)
        mu=sum(k*x[0] for k,x in obs)/n
        v=sum(k*(x[1]+(x[0]-mu)**2) for k,x in obs)/n
        mx=np.maximum.reduce([x[2] for _,x in obs])
        summary.append(dict(pairs_per_head=n,maximum=float(mx.max()),std=float(np.sqrt(np.mean(v+(mu-mu.mean())**2))),
                            head_max=mx.tolist(),head_std=np.sqrt(v).tolist()))
    out['scaled_qk']=summary
    return out


@torch.inference_mode()
def internal_eval(model,rows,seen,dest):
    model.eval()
    original=masks()
    refs=read(Path('private/v2_baselines.private.json'));refs.update(read(DATA/'new_baselines.private.json'))
    errors=[];groups=collections.defaultdict(lambda:collections.defaultdict(list))
    with np.load(DATA/'new_masks.private.npz',allow_pickle=False) as new:
        for r in rows:
            ds,pid=r['dataset'],r['id']
            for a,fc,xyz in views(r,DATA,seen):
                mk=torch.from_numpy(new[pid] if ds=='ADNI2' and a==ATLAS else original[ds,pid,a]);ij=mk.triu(1).nonzero().T
                y=predict(model,prepare_graph(fc,mk,{'true':xyz},'A2').cuda(),ij.cuda()).double()
                loss=float((y-fc[tuple(ij)].cuda().double()).square().mean())
                den,pca=refs['|'.join([ds,pid,a])]
                group='HCP' if ds in ('HCP-YA','HCP-Aging') else 'non-HCP'
                tags=['all','group/'+group,'cell/'+ds+'/'+a]
                if pca is not None:tags+=['PCA-eligible/all','PCA-eligible/'+group]
                for tag in tags:groups[tag][ds,pid].append([loss,den,pca if pca is not None else np.nan])
                errors.append(loss)
    assert len(errors)==672 and np.isfinite(errors).all()
    np.save(dest/'internal.private.npy',errors)
    ans={}
    for tag,group in groups.items():
        m,b,p=np.mean([np.mean(v,axis=0) for v in group.values()],axis=0)
        ans[tag]=dict(people=len(group),views=sum(map(len,group.values())),MSE=m,baseline_MSE=b,
                      E=100*(1-m/b),PCA_E=100*(1-p/b) if np.isfinite(p) else None)
    return ans
