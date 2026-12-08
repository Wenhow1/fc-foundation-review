"""Frozen, site-matched expanded ABIDE-I fusion comparison."""
import hashlib, json, sys, os, time, fcntl
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import fusion_trial as p

def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)

def run(smoke):
    root=p.e.FC/'runs/fusion_expanded'/('smoke' if smoke else 'formal')
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=[r for r in p.rows if p.sites['ABIDE-I/'+r['id']]!='YALE' and set(r['atlases'])=={'AAL116','CC200'}]
    train,val=[[r for r in rows if r['split']==k] for k in ('train','validation')]
    assert (len(train),len(val))==(654,30)
    bysite=defaultdict(list)
    for i,r in enumerate(val):bysite[p.sites['ABIDE-I/'+r['id']]].append(i)
    donors={}
    for ids in bysite.values():
        ids.sort(key=lambda i:hashlib.sha256(('paired11|'+val[i]['id']).encode()).digest())
        if len(ids)>1:donors.update(zip(ids,ids[1:]+ids[:1]))
    assert len(donors)==23
    pilot=sorted([r for r in p.rows if r['split']=='validation'],key=lambda r:hashlib.sha256(('pilot11|'+r['id']).encode()).digest())[:16]
    previous={r['id'] for r in pilot}
    if smoke:train=train[:2]
    epochs=2 if smoke else 4
    seen=set()
    @lru_cache(maxsize=750)
    def data(key):return p.views(byid[key],seen)
    byid={r['id']:r for r in rows}
    def make(r,src,q,arm):
        own=data(r['id'])
        if arm=='B':return p.make(own,data(src['id']),q)
        fc,xyz=own[p.A];v,sc=p.spatial(p.A,q)
        extra=p.cross_statistics(len(fc),[(np.eye(len(fc)),fc,v,np.concatenate(p.mats[p.A],1))],488)
        g=p.graph(fc,xyz,v,p.mats[p.A],extra);ix=torch.from_numpy(np.array(np.where(np.triu(sc & np.isfinite(fc),1))))
        return g,ix,torch.from_numpy(fc[tuple(ix)])
    def loss(r,src,q,arm):
        g,ix,y=make(r,src,q,arm);return (p.m(g,ix)-y).square().mean()
    par=[p.branch.alpha,p.branch.extra.weight];initial=[a.detach().clone() for a in par]
    def restore(vals):
        with torch.no_grad():
            for a,b in zip(par,vals):a.copy_(b)
    tic=time.monotonic()
    for arm in ('B','A'):
        restore(initial);opt=torch.optim.AdamW(par,lr=.00025,weight_decay=.01)
        last=root/(arm+'.pt');epoch=0
        if last.exists():
            ck=torch.load(last,weights_only=False);epoch=ck['epoch'];restore(ck['pars']);opt.load_state_dict(ck['optimizer'])
        for ep in range(epoch,epochs):
            for j,i in enumerate(np.random.default_rng(11+ep).permutation(len(train))):
                r=train[i];opt.zero_grad();l=loss(r,r,(int(i)+ep)%4,arm);assert torch.isfinite(l);l.backward();opt.step()
                if j%25==0:atomic(root/'status.json',dict(arm=arm,epoch=ep+1,step=j+1,steps_per_epoch=len(train),elapsed=time.monotonic()-tic))
            with torch.no_grad():assert torch.isfinite(loss(val[0],val[0],0,arm))
            tmp=last.with_suffix('.tmp');torch.save(dict(pars=[a.detach() for a in par],optimizer=opt.state_dict(),epoch=ep+1),tmp);tmp.replace(last)
            if smoke and ep==0:return
    cases=val[:2] if smoke else val
    scores={}
    with torch.no_grad():
        for label,arm in [('target','A'),('adapted_target','A'),('own','B'),('wrong','B')]:
            restore(torch.load(root/(arm+'.pt'),weights_only=False)['pars'])
            if label=='target':p.branch.alpha.zero_()
            scores[label]=np.array([np.nan if label=='wrong' and i not in donors else np.mean([loss(r,val[donors[i]] if label=='wrong' else r,q,arm).item() for q in range(4)]) for i,r in enumerate(cases)])
    def report(flags):
        out={}
        for k in ('target','adapted_target','wrong'):
            d=(scores[k]-scores['own'])[flags];d=d[np.isfinite(d)]
            if len(d):
                ix=np.random.default_rng(11).integers(len(d),size=(10000,len(d)))
                out[k]=dict(n=len(d),improved=int((d>0).sum()),reduction=float(d.mean()),CI95=np.quantile(d[ix].mean(1),[.025,.975]).tolist())
        return out
    primary=report(np.ones(len(cases),bool))
    result=dict(train=len(train),validation=len(cases),MSE={k:float(np.nanmean(x)) for k,x in scores.items() if np.isfinite(x).any()},paired=primary,
                outside_pilot=report(np.array([r['id'] not in previous for r in cases])),seconds=time.monotonic()-tic)
    if not smoke:result['suggest_confirm']=all(primary[k]['CI95'][0]>0 for k in ('adapted_target','wrong'))
    atomic(root/'result.json',result);atomic(root/'status.json',dict(stage='complete'))
if __name__=='__main__':
    os.umask(0o077);run(sys.argv[1]=='smoke')
