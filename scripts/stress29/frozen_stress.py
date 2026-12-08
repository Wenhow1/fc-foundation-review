"""Frozen CPU evaluation; individual intermediates never leave this job directory."""
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh, lstsq
import design
from inputs import SelfPairReadout

s=design.s
e=s.e
root=s.BASE/'stress29'
private=root/'private'
private.mkdir(exist_ok=True)
arms=('E2','D512-2L','D1024-2L')
models={}
torch.set_num_threads(1)


def write(path,obj):
    tmp=path.with_suffix('.new')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)


def rng(*keys):
    h=hashlib.sha256(json.dumps([11,*keys]).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8],'little'))


def load_models():
    for arm in arms:
        ck=torch.load(s.BASE/arm/'train/epoch_020.pt',map_location='cpu',weights_only=False)
        assert ck['step']==82260
        cfg=ck['config']
        cls,graph=(s.ScreenModel,s.graph) if arm=='E2' else (design.Design,design.graph)
        m=cls(cfg)
        s.configure_encoder(m.encoder,qk_norm=True)
        m.load_state_dict(ck['model'])
        m.eval()
        dec=m.encoder.decoder
        m.encoder.decoder=SelfPairReadout()
        models[arm]=(cfg,m,graph,dec)


def encode(arm,cell,fc,mask,xyz):
    cfg,m,graph,_=models[arm]
    g=graph(cfg,cell,fc,mask,xyz)
    h=m(g,torch.arange(len(fc)).expand(2,-1)).reshape(len(fc),cfg['width'])
    return g.fine,h


def predict(arm,h,ij):
    dec=models[arm][-1]
    chunks=[]
    for pair in ij.split(1024,dim=1):
        a,b=h[pair[0]],h[pair[1]]
        chunks.append(dec(torch.cat([a+b,(a-b).abs(),a*b],1)).flatten())
    return torch.cat(chunks).double().numpy()


def leak(arm,cell,fc,mask,xyz):
    a,x=encode(arm,cell,fc.masked_fill(mask,-.90),mask,xyz)
    b,y=encode(arm,cell,fc.masked_fill(mask,.85),mask,xyz)
    for k in a.keys():
        assert torch.equal(a[k],b[k]) if torch.is_tensor(a[k]) else a[k]==b[k]
    assert torch.equal(x,y)
    ij=mask.triu(1).nonzero().T
    assert np.array_equal(predict(arm,x,ij),predict(arm,y,ij))
    return x


def masks(panel,person,cell,fc,scatter):
    n=len(fc)
    hit=torch.zeros(n,dtype=torch.bool)
    hit[rng(panel,person,cell,'roi').choice(n,int(n*.293+.5),replace=False)]=True
    roi=(hit[:,None]|hit[None,:]).fill_diagonal_(False)
    return [('scatter',scatter,None),('roi',roi,hit)]


def basis_for(train):
    x=np.stack(train).astype('float64')
    mu=x.mean(0)
    if len(x)<=64:return mu,None
    x-=mu
    ev,u=eigh(x@x.T,subset_by_index=(len(x)-64,len(x)-1))
    if ev[0]<=np.finfo(float).eps*len(x)*ev[-1]:return mu,None
    return mu,(x.T@u)/np.sqrt(ev)


def pca(mu,basis,x,mask):
    visible=~mask
    a=basis[visible]
    gram=a.T@a
    rhs=a.T@(x[visible]-mu[visible])
    coef=np.linalg.solve(gram,rhs) if np.linalg.cond(gram)<1e10 else lstsq(a,x[visible]-mu[visible])[0]
    return mu[mask]+basis[mask]@coef


def inspect(panel,cell,people,mu,basis):
    ids=sorted(people)
    perm=rng(panel,cell,'donor').permutation(ids).tolist()
    donors=dict(zip(perm,perm[1:]+perm[:1]))
    assert len(ids)>1 and all(i!=j for i,j in donors.items())
    result=[]
    for pos,pid in enumerate(ids):
        own,xyz,scatter,targets=people[pid]
        donor=people[donors[pid]][0]
        n=len(own);tri=np.triu_indices(n,1)
        mean=torch.eye(n,dtype=own.dtype)
        mean[tri]=torch.from_numpy(mu).to(mean)
        mean=mean.triu()+mean.triu(1).T
        for kind,mask,nodes in masks(panel,pid,cell,own,scatter):
            ij=mask.triu(1).nonzero().T
            use=mask.numpy()[tri]
            sel={'all':np.ones(int(use.sum()),bool)}
            if nodes is not None:
                both=(nodes[ij[0]] & nodes[ij[1]]).numpy()
                sel.update(both=both,one=~both)
            for source,fc in [('self',own),('mismatch',donor),('mean',mean)]:
                preds={}
                for arm in arms:
                    h=leak(arm,cell,fc,mask,xyz) if pos==0 else encode(arm,cell,fc,mask,xyz)[1]
                    preds[arm]=predict(arm,h,ij)
                if basis is not None:
                    v=fc.numpy()[tri].astype(float)
                    preds['PCA64']=pca(mu,basis,v,use)
                    if pos==0:
                        assert np.array_equal(preds['PCA64'],pca(mu,basis,np.where(use,-.9,v),use))
                        assert np.array_equal(preds['PCA64'],pca(mu,basis,np.where(use,.85,v),use))
                for scan,target in targets.items():
                    y=target.numpy()[tri][use].astype(float)
                    for subset,keep in sel.items():
                        den=np.mean((y[keep]-mu[use][keep])**2)
                        err={k:float(np.mean((val[keep]-y[keep])**2)) for k,val in preds.items()}
                        result.append(dict(person=pid,donor=donors[pid],panel=panel,cell=cell,mask=kind,source=source,
                                           scan=scan,subset=subset,edges=int(keep.sum()),total=len(use),den=float(den),mse=err))
    return result


def fingerprint(cell,people):
    idx=json.loads((s.BASE/'slots45/output/partial-index.json').read_text())[cell]
    path=s.BASE/'slots45/output'/idx['file']
    assert e.sha(path)==idx['sha256']
    w=np.load(path);den=w.sum(0)
    pool=torch.tensor((w/np.where(den==0,1,den)).T,dtype=torch.float32)
    empty=torch.tensor(den==0,dtype=torch.float32)
    ids=sorted(people)
    results=[]
    for arm in arms:
        feats=defaultdict(lambda:[[],[]])
        for j,pid in enumerate(ids):
            _,xyz,scatter,targets=people[pid]
            for t,scan in enumerate(('REST1','REST2')):
                fc=targets[scan];n=len(fc);tri=np.triu_indices(n,1)
                if j==0:
                    h=leak(arm,cell,fc,scatter,xyz)
                    assert torch.isfinite(pool@h).all()
                    a,b=[fc.masked_fill(scatter,v) for v in (-.9,.85)]
                    assert torch.equal(a[~scatter],b[~scatter])
                h=encode(arm,cell,fc,torch.zeros_like(scatter),xyz)[1]
                for label,x in [('flat',h.flatten()),('slots',torch.cat(((pool@h).flatten(),empty))),('mean',h.mean(0)),('fc',fc[tri])]:
                    feats[label][t].append(x.numpy())
        for label,pair in feats.items():
            def norm(arr):
                x=np.stack(arr).astype(float);x-=x.mean(1,keepdims=True)
                length=np.linalg.norm(x,axis=1,keepdims=True)
                return x/np.where(length>0,length,np.nan)
            sims=norm(pair[0])@norm(pair[1]).T
            for i,row in enumerate(sims):
                best=np.flatnonzero(np.isfinite(row)&(row==np.nanmax(row))) if np.isfinite(row).any() else []
                winner=ids[best[0]] if len(best)==1 else None
                results.append(dict(arm=arm,cell=cell,feature=label,person=ids[i],winner=winner,hit=int(winner==ids[i])))
    return results


def summarize():
    groups=defaultdict(lambda:defaultdict(list));finger=defaultdict(list)
    for path in private.glob('*.json'):
        data=json.loads(path.read_text())
        for r in data:
            if 'winner' in r:
                finger[(r['arm'],r['cell'],r['feature'])].append(r['hit']);continue
            for model,mse in r['mse'].items():
                for coverage in (['all','pca_eligible'] if 'PCA64' in r['mse'] else ['all']):
                    if model=='PCA64' and coverage=='all':continue
                    key=(r['panel'],r['scan'],r['mask'],r['subset'],r['source'],coverage,model)
                    groups[key][r['person']].append([mse,r['den'],r['edges']/r['total']])
    out={}
    for key,g in groups.items():
        err,den,frac=np.mean([np.mean(v,axis=0) for v in g.values()],axis=0)
        out['/'.join(key)]=dict(n=len(g),views=sum(map(len,g.values())),MSE=err,E=100*(1-err/den),fraction=frac)
    write(root/'aggregate.json',dict(completion_groups=len(list(private.glob('*.json'))),reconstruction=out,
          fingerprint={'/'.join(k):dict(n=len(v),hits=sum(v),top1=np.mean(v)) for k,v in finger.items()}))


@torch.inference_mode()
def run():
    load_models()
    train,val,cache,tables=e.data()
    original=e.w.masks()
    hcp=defaultdict(dict)
    for a,b in zip(cache['validation'],cache['second']):
        key=a['subject_key'];assert key==b['subject_key']
        for v,w in zip(a['views'],b['views']):
            assert v['atlas_id']==w['atlas_id']
            fc=v['fc'];cell='HCP-Aging/'+e.SIZES[len(fc)]
            hcp[cell][str(key)]=(fc,tables[key[0],len(fc)]['true'],e.stable.make_mask(a,v,'validation',0),
                                  dict(REST1=fc,REST2=w['fc']))
    assert len(hcp)==5 and all(len(x)==72 for x in hcp.values())
    for cell,people in sorted(hcp.items(),key=lambda x:('Schaefer116' not in x[0],x[0])):
        p=private/('finger-'+cell.replace('/','_')+'.json')
        if not p.exists():
            write(root/'status.json',dict(stage='fingerprint',cell=cell))
            write(p,fingerprint(cell,people));summarize()
    seen=set()
    cells=sorted(e.index('base'))
    assert len(cells)==26
    with np.load(e.DATA/'new_masks.private.npz') as new:
        for cell in cells:
            ds,atlas=cell.split('/')
            panels=['v217']+(['hcp72'] if cell in hcp else [])
            paths={k:private/(k+'-'+cell.replace('/','_')+'.json') for k in panels}
            if all(p.exists() for p in paths.values()):continue
            write(root/'status.json',dict(stage='reconstruction',cell=cell))
            vectors=[];subset={}
            for r in itertools.chain(train,val):
                if r['dataset']!=ds or (atlas not in r['atlases'] and not ('additional' in r and atlas=='AAL116sphere')):continue
                for a,fc,xyz in e.w.views(r,e.DATA,seen):
                    if a!=atlas:continue
                    if r['split']=='train':
                        vectors.append(fc.numpy()[np.triu_indices(len(fc),1)])
                    else:
                        pid=r['id']
                        mask=new[pid] if (ds,atlas)==('ADNI2','AAL116sphere') else original[ds,pid,a]
                        subset[pid]=(fc,xyz,torch.from_numpy(mask),dict(single=fc))
            mu,basis=basis_for(vectors);del vectors
            for panel,path in paths.items():
                if not path.exists():
                    people=subset if panel=='v217' else hcp[cell]
                    write(path,inspect(panel,cell,people,mu,basis));summarize()
    assert len(list(private.glob('*.json')))==36
    write(root/'status.json',dict(stage='complete',files=36))
if __name__=='__main__':run()
