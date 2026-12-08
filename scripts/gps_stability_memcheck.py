import torch,json,math
from gps_stability_run import cfg,configure_gpu,make_model,prepare_graph,predict
from gps_capacity_run import process_mib
from fcfoundation.model import edge_mask
configure_gpu()
m=make_model(cfg('S2',13),'A2').cuda()
opt=torch.optim.AdamW(m.parameters(),lr=.0005)
gs=[]
for n in [116,416,246,379,349]:
    x=torch.rand(n,n)*2-1;x=(x+x.T)/2;x.fill_diagonal_(1)
    mask=edge_mask(x,.5,777)
    gs.append((prepare_graph(x,mask,{'true':torch.rand(n,3)},'A2'),mask.triu(1).nonzero().T))
peak=0
for t in range(3):
    opt.zero_grad(set_to_none=True)
    for g,ij in gs:
        from copy import deepcopy
        gpu=deepcopy(g).cuda();p=predict(m,gpu,ij.cuda());p.square().mean().backward()
        peak=max(peak,process_mib())
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    with torch.inference_mode():
        def hook(mod,args,kw):
            _,p=mod.forward(*args,**dict(kw,need_weights=True,average_attn_weights=False))
            _=(-(p*p.clamp_min(1e-38).log()).sum(-1).mean()/math.log(p.shape[-1]), (p.amax(-1)>=.95).float().mean())
        hooks=[l.attn.register_forward_pre_hook(hook,with_kwargs=True) for l in m.layers]
        for g,ij in gs:
            y=predict(m,deepcopy(g).cuda(),ij.cuda()).double();_= (y-torch.rand_like(y)).square().mean()
            torch.cuda.synchronize();peak=max(peak,process_mib())
        for h in hooks:h.remove()
print(json.dumps({'sampled_process_MiB':peak,'reserved_peak_MiB':torch.cuda.max_memory_reserved()/2**20}))
