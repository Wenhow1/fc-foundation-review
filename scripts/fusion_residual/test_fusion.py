"""Fit linear residual predictors in sample space and evaluate fixed HCP-Aging masks."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

NAMES={116:'Schaefer116',246:'BN246',349:'Gordon349',379:'Glasser379',416:'Schaefer416'}
SCHOOL=Path('/data2/project-user/neurostorm_2d/fc_foundation')
AUTO=Path('/root/autodl-tmp/fc')
DATA=AUTO/'data'
PRED=('A','self','wrong','A_again')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def quad(k):return hashlib.sha256(f'11|{k[0]}|{k[1]}|fixed'.encode()).digest()[0]%4
def dump(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False,indent=2));os.replace(tmp,p)


def signed_rows(data):
    p=data/'task21_scale/v21/index.private.json'
    assert sha(p)==read(p.parent/'receipt.json')['files'][p.name]
    rows=read(p)
    return {r['id']:r for r in rows if r['dataset']=='HCP-Aging' and r['split']=='train' and set(r['atlases'])==set(NAMES.values())}


def freeze(out):
    rows=signed_rows(SCHOOL);b=SCHOOL/'line_a_20261116'
    assert sha(b/'pairs.private.json')==read(b/'freeze.json')['private_manifest_sha256']
    keys=sorted(k[1] for k in (r['key'] for r in read(b/'pairs.private.json')) if k[0]=='A02' and k[1] in rows)
    assert len(keys)==len(set(keys))==546
    split=read(SCHOOL/'stage1_scale_20261111/run/split.private.json')
    assert {('A02',k) for k in keys}<=set(map(tuple,split['train']))
    valid=[tuple(k) for k in split['validation']]
    assert len(valid)==72 and set(valid).isdisjoint(('A02',k) for k in keys)
    dump(out/'train.private.json',keys)


def spatial(s,n,q):
    bits=np.asarray(s['HCP-Aging/'+NAMES[n]],bool)
    ext=bits.any(1)&~bits[:,q]; interior=(bits.sum(1)==1)&bits[:,q]
    i,j=np.triu_indices(n,1)
    return ext,ext[i]&ext[j],bits.any(1)[i]&bits.any(1)[j]&(interior[i]|interior[j])


def absence(s,weights,n,q):
    _,_,sc=spatial(s,n,q);i,j=np.triu_indices(n,1);ix=i[sc];jx=j[sc];coverage=[]
    for b in NAMES:
        if b==n:continue
        o=weights['HCP-Aging/'+NAMES[n]+'|HCP-Aging/'+NAMES[b]]
        ext,_,_=spatial(s,b,q)
        mass=o[:,ext].sum(1)
        assert not np.any((mass[ix]>0)&(mass[jx]>0))
        coverage.append(mass)
    c=np.mean(coverage,axis=0)
    return np.maximum(c[ix],c[jx])


def ridge(k,train,test):
    g=k[train][:,train]; cross=k[test][:,train]
    cm=g.mean(0);mu=cm.mean()
    g=g-cm[None,:]-cm[:,None]+mu
    cross=cross-cm[None,:]-cross.mean(1,keepdim=True)+mu
    lam=.01*g.diag().mean()
    assert lam>0
    w=torch.linalg.solve(g+lam*torch.eye(len(train),device=k.device,dtype=k.dtype),cross.T).T
    return w-w.mean(1,keepdim=True)+1/len(train)


def operators(grams,n,t,test_n):
    dev=grams[n].device
    tr=torch.arange(t,device=dev);ev=torch.arange(t,t+test_n,device=dev)
    folds=np.array_split(np.random.default_rng(11).permutation(t),5)
    oa=torch.zeros((t,t),dtype=torch.float64,device=dev)
    for group in folds:
        ii=tr[torch.as_tensor(group,device=dev)]
        ff=tr[~torch.isin(tr,ii)]
        oa[ii[:,None],ff]=ridge(grams[n],ff,ii)
    assert torch.count_nonzero(oa.diag())==0
    resid=torch.eye(t,dtype=oa.dtype,device=dev)-oa
    a=ridge(grams[n],tr,ev)
    b=sum(v for k,v in grams.items() if k!=n)/4
    rng=np.random.default_rng(11)
    def donor(count):
        order=rng.permutation(count);p=np.empty(count,int);p[order]=np.roll(order,1)
        assert np.all(p!=np.arange(count))
        return torch.as_tensor(p,device=dev)
    it,ie=donor(t),donor(test_n)+t
    out=torch.stack([a,a+ridge(b,tr,ev)@resid,a+ridge(b,it,ie)@resid,a+a@resid])
    assert torch.isfinite(out).all() and (out.sum(-1)-1).abs().max()<1e-8
    return out.cpu().numpy()


def fit(out,device):
    keys=read(out/'train.private.json');rows=signed_rows(DATA)
    assert len(keys)==546 and set(keys)<=rows.keys()
    cache=torch.load(DATA/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False,map_location='cpu')
    va=cache['validation'];vkeys=[tuple(r['subject_key']) for r in va]
    assert len(set(vkeys))==len(va)==72 and not set(vkeys)&{('A02',k) for k in keys}
    support=read(AUTO/'ops/task31/support.json')
    if device=='cpu':keys=keys[:12];va=va[:5]
    root=DATA/'coordinate_v2_task17/revision-6ibr87eg'
    grams=[{} for _ in range(4)]
    for n,a in NAMES.items():
        tri=np.triu_indices(n,1);X=[]
        for k in keys:
            r=rows[k];p=(root/r['cache']).resolve();assert p.is_relative_to((root/'people').resolve())
            assert sha(p)==r['sha256']
            with np.load(p) as f:X.append(f['fc_'+a][tri])
        for r in va:
            v,=[v for v in r['views'] if len(v['fc'])==n]
            X.append(v['fc'].numpy()[tri])
        x=torch.as_tensor(np.stack(X),device=device,dtype=torch.float64)
        for q in range(4):
            vis=spatial(support,n,q)[1]
            z=x[:,torch.as_tensor(vis,device=device)]
            grams[q][n]=z@z.T/z.shape[1]
        del x,z,X
    folder=out/('smoke' if device=='cpu' else 'weights');folder.mkdir(exist_ok=True)
    direct=np.load(AUTO/'ops/task31/direct.npz')
    for q,g in enumerate(grams):
        data={}
        for n in NAMES:
            absence(support,direct,n,q)
            data[str(n)]=operators(g,n,len(keys),len(va))
        np.savez(folder/f'q{q}.npz',**data)
        with np.load(folder/f'q{q}.npz') as f:assert np.isfinite(f['116']).all()
    dump(folder/'receipt.json',dict(people=len(keys),dev=len(va),order=vkeys[:len(va)],train_sha256=sha(out/'train.private.json'),
        masks_sha256=sha(AUTO/'ops/task31/support.json'),overlap_sha256=sha(AUTO/'ops/task31/direct.npz'),device=device))


def score(out):
    folder=out/'weights';rec=read(folder/'receipt.json');assert rec['device']=='cuda'
    assert sha(out/'train.private.json')==rec['train_sha256']
    keys=read(out/'train.private.json')
    val=torch.load(SCHOOL/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False,map_location='cpu')['second']
    assert [list(r['subject_key']) for r in val]==rec['order']
    tr=torch.load(SCHOOL/'line_a_20261116/train_rest2.private.pt',mmap=True,weights_only=False,map_location='cpu')
    allowed=set(keys);people={r['subject_key'][1]:r for r in tr if r['subject_key'][0]=='A02' and r['subject_key'][1] in allowed}
    geom=SCHOOL/'school_move_3132/ops/task31';support=read(geom/'support.json');direct=np.load(geom/'direct.npz')
    assert sha(geom/'support.json')==rec['masks_sha256'] and sha(geom/'direct.npz')==rec['overlap_sha256']
    raw=np.zeros((72,5,5));strata=np.zeros((3,72,5,6))
    def vec(r,n,tri):
        v,=[v for v in r['views'] if len(v['fc'])==n]
        return v['fc'].numpy()[tri]
    for j,n in enumerate(NAMES):
        tri=np.triu_indices(n,1)
        y=np.stack([vec(people[k],n,tri) for k in keys])
        truth=np.stack([vec(r,n,tri) for r in val])
        for q in range(4):
            ids=np.array([i for i,r in enumerate(val) if quad(r['subject_key'])==q])
            sc=spatial(support,n,q)[2];frac=absence(support,direct,n,q);yb=y[:,sc].astype(float)
            with np.load(folder/f'q{q}.npz') as f:w=f[str(n)][:,ids]
            pred=w@yb; target=truth[ids][:,sc]
            err=(np.concatenate([np.broadcast_to(yb.mean(0),(1,len(ids),sc.sum())),pred])-target)**2
            raw[ids,j]=err.mean(-1).T
            for ix,mask in enumerate([frac==0,(frac>0)&(frac<=.5),frac>.5]):
                strata[ix,ids,j,:5]=err[:,:,mask].sum(-1).T
                strata[ix,ids,j,5]=mask.sum()
    assert np.isfinite(raw).all() and (raw>0).all()
    methods=['group_mean',*PRED];draw=np.random.default_rng(11).integers(72,size=(10000,72))
    def result(a):
        mu=a.mean(0);boot=100*(1-a[draw].mean(1)/a[draw,0].mean(1)[:,None])
        E=100*(1-mu/mu[0]);diff={}
        for i in (1,3,4):
            diff['self-'+methods[i]]=[E[2]-E[i],*np.quantile(boot[:,2]-boot[:,i],[.025,.975])]
        return dict(E=dict(zip(methods,E)),paired=diff)
    overall=result(raw.mean(1))
    outdata=dict(overall=overall,by_atlas={NAMES[n]:result(raw[:,j]) for j,n in enumerate(NAMES)},coverage={})
    for ix,s in enumerate(strata):
        v=s.sum((0,1));outdata['coverage'][str(ix)]=dict(edge_instances=int(v[-1]),MSE=(v[:5]/v[-1]).tolist() if v[-1] else None)
    outdata['pass']=all(overall['paired'][k][1]>0 for k in ('self-A','self-wrong'))
    dump(out/'result.json',outdata)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','cpu','cuda','score']);p.add_argument('directory',type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    if a.action=='freeze':freeze(a.directory)
    elif a.action=='score':score(a.directory)
    else:
        if a.action=='cuda':torch.cuda.set_per_process_memory_fraction(.12)
        fit(a.directory,a.action)
