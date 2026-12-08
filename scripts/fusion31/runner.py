"""Fusion arms and CPU input gates using a single common graph builder."""
import hashlib,json,sys,time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import engine as e
from features import graph,cross_statistics,fusion_model,masks
from train import seal
from runtime23 import config
op=Path(__file__).resolve().parent
run=e.FC/'runs/task31'
O=np.load(op/'direct.npz')
support=json.loads((op/'support.json').read_text())
@lru_cache(None)
def spatial(cell,q):return masks(np.array(support[cell],bool),q)
@lru_cache(None)
def mats(cell):return [e.membership(cell,s,False).numpy() for s in e.B]
def views(r,seen):
    return {r['dataset']+'/'+a:(fc.numpy(),xyz.numpy()) for a,fc,xyz in e.w.views(r,e.DATA,seen)}
@lru_cache(None)
def mapping(key):return O[key]
@lru_cache(None)
def joined(cell):return np.concatenate(mats(cell),1)
def make(cell,own,donor,q,arm):
    fc,xyz=own[cell];visible,score=spatial(cell,q)
    sources=[(mapping(a),x,spatial(b,q)[0],joined(b)) for b,(x,_) in donor.items() if b!=cell for a in [cell+'|'+b]]
    extra=cross_statistics(len(fc),sources,disabled=arm=='F0')
    return graph(fc,xyz,visible,mats(cell),extra),torch.from_numpy(np.array(np.where(np.triu(score & np.isfinite(fc),1))))
def donors(rows):
    groups=defaultdict(list);ans={}
    for i,r in enumerate(rows):
        atl=tuple(sorted(r['atlases']+(['AAL116sphere'] if 'additional' in r else [])))
        groups[r['dataset'],atl].append(i)
    rng=np.random.default_rng(11)
    for (_,atl),ids in sorted(groups.items()):
        if len(atl)>1:assert len(ids)>1
        ordered=rng.permutation(ids)
        ans.update(zip(ordered,np.roll(ordered,1)))
    return ans
def quadrant(ds,p,ep):
    return hashlib.sha256(f'11|{ds}|{p}|{ep}'.encode()).digest()[0]%4
def cpu():
    model=fusion_model(config('C0')).eval();seen=set();checked=set();cases=0
    rows=[r for r in e.read(e.DATA/'index.private.json') if r['split']=='train']
    assert len(rows)==4113
    for r in rows:
        cells=frozenset(r['dataset']+'/'+a for a in r['atlases']+(['AAL116sphere'] if 'additional'in r else []))
        if cells in checked:continue
        own=views(r,seen);assert own.keys()==cells
        with torch.no_grad():
            for q in range(4):
                def altered(kind):
                    out={}
                    for c,(x,xyz) in own.items():
                        z=x.copy();ij=np.triu(~spatial(c,q)[0]&np.isfinite(x),1).nonzero()
                        vals=(np.random.default_rng(11).permutation(z[ij]) if kind==2 else [-.3125,.4375][kind])
                        z[ij]=vals;z[ij[::-1]]=vals;out[c]=z,xyz
                    return out
                for cell in own:
                    g,ix=make(cell,own,own,q,'F1');y=model(g,ix)
                    for kind in range(3):
                        mod=altered(kind)
                        for target in ([own,mod] if kind==2 else [mod]):
                            g2,i2=make(cell,target,mod,q,'F1')
                            for key in ('x','edge_index','edge_attr'):assert torch.equal(g.fine[key],g2.fine[key])
                            assert torch.equal(ix,i2) and torch.equal(y,model(g2,ix));cases+=1
        checked.add(cells)
    assert len(set.union(*map(set,checked)))==26
    e.dump(run/'cpu23.json',dict(passed=[2,3],cases=cases,viewsets=len(checked)))
def mean_file(train):
    sums={};counts={};seen=set()
    for r in train:
        for c,(x,_) in views(r,seen).items():
            if c not in sums:sums[c]=np.zeros(x.shape);counts[c]=np.zeros(x.shape)
            ok=np.isfinite(x);sums[c]+=np.where(ok,x,0);counts[c]+=ok
    return {c:np.divide(v,counts[c],out=np.full_like(v,np.nan),where=counts[c]>0) for c,v in sums.items()}
def formal(arm):
    assert e.read(run/'release.json')['pca_gain_pp']>0
    e.configure();train,val,cache,tables=e.data();seen=set();cfg=config('C0');model=fusion_model(cfg).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01)
    mu=mean_file(train);dt=donors(train);dv=donors(val);d=run/arm;d.mkdir(exist_ok=True,parents=True)
    history=[];best=None;binding=[e.sha(op/'direct.npz'),arm]
    if (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',weights_only=False,map_location='cpu');assert ck['binding']==binding
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);history=ck['history'];best=ck['best']
        torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
        seal(d,len(history),history[-1]['best_now'])
    for ep in range(len(history)+1,11):
        model.train()
        for pos,i in enumerate(torch.randperm(len(train),generator=torch.Generator().manual_seed(11+ep)).tolist(),1):
            r=train[i];own=views(r,seen);src=views(train[dt[i]],seen) if arm=='F1R' else own;q=quadrant(r['dataset'],r['id'],ep)
            t=(ep-1)*len(train)+pos;opt.param_groups[0]['lr']=cfg['lr']*min(1,(t-1)/1667);opt.zero_grad(set_to_none=True)
            for c,(x,_) in own.items():
                g,ix=make(c,own,src,q,arm);assert ix.shape[1]
                pred=model(g.cuda(),ix.cuda());loss=(pred-torch.from_numpy(x[tuple(ix)]).cuda()).square().mean()
                assert torch.isfinite(loss);(loss/len(own)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        model.eval();hcp=[];internal=[]
        def scans(r):
            return {'HCP-Aging/'+e.SIZES[len(v['fc'])]:(v['fc'].numpy(),tables[r['subject_key'][0],len(v['fc'])]['true'].numpy()) for v in r['views']}
        perm=np.random.default_rng(11).permutation(72);other=dict(zip(perm,np.roll(perm,1)))
        with torch.no_grad():
            for i,(r,s) in enumerate(zip(cache['validation'],cache['second'])):
                own=scans(r);target=scans(s);src=scans(cache['validation'][other[i]]) if arm=='F1R' else own
                q=quadrant(*r['subject_key'],'fixed');line=[]
                for c in sorted(own):
                    g,ix=make(c,own,src,q,arm);y=model(g.cuda(),ix.cuda()).cpu().double().numpy();base=mu[c][tuple(ix)]
                    vals=[x[c][0][tuple(ix)] for x in (own,target)];ok=np.isfinite(base)&np.isfinite(vals).all(0);assert ok.any()
                    line.append([[((y[ok]-z[ok])**2).mean(),((base[ok]-z[ok])**2).mean()] for z in vals])
                hcp.append(line)
            for i,r in enumerate(val):
                own=views(r,seen);src=views(val[dv[i]],seen) if arm=='F1R' else own
                for c,(x,_) in own.items():
                    g,ix=make(c,own,src,quadrant(r['dataset'],r['id'],'fixed'),arm)
                    y=model(g.cuda(),ix.cuda()).cpu().double().numpy();z=x[tuple(ix)];base=mu[c][tuple(ix)];ok=np.isfinite(base);assert ok.any()
                    internal.append((i,c,len(own),float(((y[ok]-z[ok])**2).mean()),float(((base[ok]-z[ok])**2).mean())))
        h=np.array(hcp);assert h.shape==(72,5,2,2)
        np.save(d/f'h{ep}.private.npy',h);e.dump(d/f'i{ep}.private.json',internal)
        mse=float(np.mean([np.mean([z[3] for z in internal if z[0]==i]) for i in range(217)]))
        better=best is None or mse<best
        if better:best=mse
        v=h.mean((0,1));history.append(dict(epoch=ep,REST=(100*(1-v[:,0]/v[:,1])).tolist(),best_now=better))
        e.w.save_state(d/'last.pt',model,opt,cfg,t,history,{},best,binding);seal(d,ep,better);e.dump(d/'epochs.json',history)
    if all((run/a/'epochs.json').exists() and len(e.read(run/a/'epochs.json'))==10 for a in ['F0','F1','F1R']):
        from fusion_report import report
        report(run)
if __name__=='__main__':cpu() if sys.argv[1]=='cpu' else formal(sys.argv[1])
