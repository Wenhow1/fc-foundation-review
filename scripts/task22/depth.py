"""Read signed depth curves and measure smoothing on the two fixed panels."""
from collections import defaultdict
import importlib.util
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

import numpy as np
from external16.protocol import digest, read, write
from frozen_checkpoint import bind, torch
from task22.reconstruction import rest_errors,rest_inputs
from task22.registry import MODEL,OUT
from v2_release import GEOMETRY
from v2_train import Clean

OLD = ('D1024-2L','D1024-1L')
NEW = ('C2',MODEL)
EPOCHS = (5,10,15,20)


def old_module():
    path = Q/'rest2-depth-recheck1206/score.py'
    spec = importlib.util.spec_from_file_location('depth_previous',path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def history():
    for tag in OLD:
        folder = Q.parent/'arch25'/tag/'train'
        if not (folder/'epochs.json').is_file():
            continue
        rows = read(folder/'epochs.json')['history']
        checkpoints = []
        ref = folder/'epoch_020.pt'
        sha = None
        cfg = {}
        done = read(folder/'done.json')
        assert done==dict(epoch=20,updates=82260)
        if ref.is_file():
            ck = torch.load(ref,map_location='cpu',mmap=True,weights_only=False)
            assert ck['step']==done['updates'] and ck['config']['architecture']==tag
            sha=digest(ref)
            cfg = {k:ck['config'][k] for k in ('lr','width','layers','heads','seed') if k in ck['config']}
        else:
            design = old_module().design
            reported = design.config(tag)
            cfg = {k:reported[k] for k in ('lr','width','layers','heads','seed') if k in reported}
            cfg['source']='registered design.py and E2 configuration'
        for row in rows:
            val = row['v21']['all']
            assert val['people']==217
            checkpoints.append(dict(epoch=row['epoch'],mse=val['MSE'],rest=row['hcp']['E'][1]))
        write(OUT/f'{tag}-depth.json',dict(tag=tag,steps=done['updates'],train_n=4113,val_n=217,
             source=str(folder/'epochs.json'),checkpoint=sha,config=cfg,score=checkpoints))



def curve(tag):
    model,build,last,path,_ = bind(tag)
    before = {r['epoch']:r['val_recon'] for r in last['history']}
    result = []
    for epoch in EPOCHS:
        if epoch==20:
            score = read(Q/'eval'/tag/'reconstruction.json')['rest']
            result.append(dict(epoch=epoch,rest=score,mse=before[epoch],source=str(path),sha=digest(path)))
            continue
        candidate = D/'private'/'weights'/f'{tag}-E{epoch}.pt' if tag=='C2' else path.with_name(f'epoch_{epoch:03}.pt')
        if not candidate.is_file():
            result.append(dict(epoch=epoch,rest=None,mse=before[epoch],source=str(candidate)))
            continue
        ck = torch.load(candidate,map_location='cpu',mmap=True,weights_only=False)
        if not (ck['epoch']==epoch and ck['config']==last['config'] and ck['history']==last['history'][:epoch]):
            result.append(dict(epoch=epoch,rest=None,mse=before[epoch],source=str(candidate),reason='checkpoint binding mismatch'))
            continue
        local = D/'private'/f'{tag}-E{epoch}-rest.json'
        sha = digest(candidate)
        if local.is_file():
            saved = read(local)
            assert saved['sha']==sha
            score = saved['rest']
        else:
            model.load_state_dict(ck['model'],strict=True)
            errors,den = rest_errors(model,build)
            score = float(100*(1-errors.mean()/den.mean()))
            write(local,dict(sha=sha,rest=score,errors=errors.tolist()))
        result.append(dict(epoch=epoch,rest=score,mse=before[epoch],source=str(candidate),sha=sha))
    cfg = last['config']
    write(OUT/f'{tag}-depth.json',dict(tag=tag,steps=last['step'],train_n=3717,val_n=191,
                                     config={k:cfg[k] for k in ('batch','arm','weight','lr_per_person','decoder','seed')},
                                     score=result))
    if tag=='C2':
        r = {x['epoch']:x['rest'] for x in result}
        branch = 'hold'
        if r[15] is not None and r[20]>r[15]:
            branch = 'long'
        elif all(v is not None for v in r.values()) and max(r[5],r[10])>=max(r[15],r[20]) and r[20]<=r[15]:
            branch = 'restore'
        write(OUT/'depth-decision.json',dict(branch=branch,scores=r))


def panels():
    from hcp_coordinate_holdout import FAMILIES
    first,_,coords,_ = rest_inputs()
    yield ('REST1',72,((str(a['subject_key']),[
        ('HCP-Aging/'+FAMILIES[len(v['fc'])],v['fc'],coords[a['subject_key'][0],len(v['fc'])]['true'])
        for v in a['views']]) for a in first))
    data = Clean()
    data.use_double_holdout('Clean',design=True)
    assert len(data.validation)==191
    yield ('validation',191,((k,[(GEOMETRY.get(k.split('/')[0]+'/'+a,k.split('/')[0]+'/'+a),fc,xyz)
                                 for a,fc,xyz in data.views(k)]) for k in data.validation))


@torch.inference_mode()
def smooth(tag):
    if tag in OLD:
        old = old_module()
        model,cfg = old.old_bind(tag)
        layers,norms = model.encoder.layers,model.encoder.norms
        path = Q.parent/'arch25'/tag/'train/epoch_020.pt'
    else:
        model,build,_,path,_ = bind(tag)
        layers,norms = model.layers,model.norms
    entropy = {}
    outputs = {}
    handles = []
    def attention(layer):
        def keep(_,args,kw):
            return args,dict(kw,need_weights=True,average_attn_weights=False)
        def collect(_,args,kw,out):
            p = out[1][0].double()
            assert p.ndim==3 and p.shape[1]==p.shape[2]
            entropy[layer] = (-(p*p.clamp_min(1e-300).log()).sum(-1).mean(-1)/np.log(p.shape[-1])).numpy()
        return keep,collect
    for i,(layer,norm) in enumerate(zip(layers,norms,strict=True),1):
        pre,post = attention(i)
        handles.extend((layer.attn.register_forward_pre_hook(pre,with_kwargs=True),
                        layer.attn.register_forward_hook(post,with_kwargs=True),
                        norm.register_forward_hook(lambda m,args,y,i=i: outputs.update({i:y.detach()}))))
    try:
        info = {}
        for panel,n,rows in panels():
            sums = defaultdict(list)
            cross = {}
            for j,(_,views) in enumerate(rows,1):
                each = defaultdict(list)
                for cell,fc,coords in views:
                    blank = torch.zeros_like(fc,dtype=torch.bool)
                    entropy.clear()
                    outputs.clear()
                    if tag in OLD:
                        g = old.design.graph(cfg,cell,fc,blank,coords)
                        x,inp = g.fine,model.encoder.input
                        h = torch.cat((inp.position(x.x[:,-3:]),inp.statistics(x.x[:,:-3]),
                                       model.profiles[x.atlas](x.profile)),1)
                        outputs[0] = h
                        batch = x.edge_index.new_zeros(len(h))
                        for layer,norm in zip(layers,norms,strict=True):
                            h = norm(layer(h,x.edge_index,batch,edge_attr=x.edge_attr))
                    else:
                        a,p,g = build(cell,fc,coords,blank,None,False)
                        outputs[0] = torch.cat((model.position(g.x[:,:3]),model.network(g.x[:,3:]),
                                                model.profiles[a](p)),1)
                        model.encode([(a,p,g)])
                    for layer,h in outputs.items():
                        x = torch.nn.functional.normalize(h,dim=1)
                        cosine = float((x.sum(0).square().sum()-x.square().sum())/(len(x)*(len(x)-1)))
                        each[layer].append(np.r_[cosine, entropy.get(layer,[])])
                        name = (cell,layer)
                        h = h.numpy().astype(np.float64)
                        if name not in cross:
                            cross[name] = [0,np.zeros_like(h),np.zeros_like(h)]
                        v = cross[name]
                        v[0] += 1
                        v[1] += h
                        v[2] += h*h
                for layer in each:
                    sums[layer].append(np.mean(each[layer],axis=0))
                if j%25==0:
                    write(OUT/'smooth-progress.json',dict(tag=tag,panel=panel,done=j,total=n))
            assert j==n
            info[panel] = []
            for layer,person in sorted(sums.items()):
                values = np.mean(person,axis=0)
                strata = [dict(cell=cell,n=count,sd=float(np.sqrt(np.maximum(s2/count-(s1/count)**2,0)).mean()))
                          for (cell,k),(count,s1,s2) in sorted(cross.items()) if k==layer and count>1]
                info[panel].append(dict(layer=layer,n=n,cosine=values[0],entropy=values[1:].tolist(),
                                        cross_people_sd=float(np.average([r['sd'] for r in strata],
                                                                         weights=[r['n'] for r in strata])),
                                        strata=strata))
            write(OUT/f'{tag}-smooth.json',dict(sha=digest(path),panels=info))
    finally:
        for handle in handles:
            handle.remove()


if __name__=='__main__':
    os.umask(0o077)
    mode = sys.argv[1]
    if mode=='curve':
        history()
        for tag in NEW:
            curve(tag)
    elif mode=='smooth':
        for tag in (OLD[0],*NEW):
            smooth(tag)
