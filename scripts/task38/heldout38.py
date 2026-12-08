"""School CPU, final checkpoint only. Export aggregate tables; private pairs stay here."""
from functools import lru_cache
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import engine as e
from model23 import Model, prepare
from train38 import groups

ROOT=e.FC/'runs/task38'
BANK=e.FC/'data/task37_fusion/private'
SCAN='b6f4db062294dfd6545c4e0e006305248527eb49dc1cbdeaeefa569b9f653ffa'

UNIFORM = BANK.parent/'uniform/private'
# Bound by task 37 commit 6c18551 (power_cache_check.json).
UNIFORM_INDEX_SHA = 'c7b1635ce0a3849bf4f64b4f6d3e0e8b6c3b1284e4c3aaed07b22041085591f5'
ADHD_ATLASES = {'Power264','AAL116sphere','CC200sphere'}

@lru_cache(None)
def uniform_index():
    index=UNIFORM/'inputs.json'
    assert e.sha(index)==UNIFORM_INDEX_SHA
    return e.read(index)['rows']

def apply_uniform(key,views):
    # Apply after task 37's single-run AAL/CC overrides. Only Power differs
    # from that intermediate state, including small float32 differences.
    rec=uniform_index()[key]
    assert set(views)==set(rec['source_sha256'])==ADHD_ATLASES
    path=UNIFORM/rec['file']
    assert path.parent==UNIFORM and e.sha(path)==rec['sha256']
    with np.load(path,allow_pickle=False) as patch:
        assert set(patch.files)==set(rec['changed'])=={'Power264'}
        old,xyz=views['Power264'];x=patch['Power264']
        assert x.shape==tuple(old.shape) and np.isfinite(x).all()
        views['Power264']=(torch.from_numpy(x.copy()),xyz)

def panels():
    tr,val,cache,tables=e.data()
    assert e.sha(BANK/'scans.json')==SCAN
    scans=e.read(BANK/'scans.json')['people']
    actual={r['dataset']+'/'+r['id'] for rows in groups(tr,scans).values() for r in rows}
    assert len(actual)==3003
    train={r['dataset']+'/'+r['id'] for r in tr}
    seen=set();private_keys=set();counts=defaultdict(int)
    manifests={n:e.read(e.FC/f'data/task16_atlas_order_20261118/private/run_manifest_{n}.json') for n in (268,368)}
    for r in cache['validation']:
        cohort,pid=r['subject_key'];assert cohort=='A02'
        ds='HCP-Aging';key=ds+'/'+pid
        assert key not in train|actual|private_keys;private_keys.add(key)
        views={e.SIZES[len(v['fc'])]:(v['fc'],tables[cohort,len(v['fc'])]['true']) for v in r['views']}
        assert len(views)==5
        yield '72',ds,key,views
    assert len(private_keys)==72 and len(val)==217
    for r in val:
        ds,pid=r['dataset'],r['id'];key=ds+'/'+pid
        assert key not in train|actual|private_keys;private_keys.add(key)
        if len(r['atlases'])<2 or not (ds.startswith('HCP-') or key in scans or ds=='YaleNeuroConnect'):continue
        views={a:(x,xyz) for a,x,xyz in e.w.views(r,e.DATA,seen)}
        rec=scans.get(key,{})
        if 'file' in rec:
            p=BANK/rec['file'];assert e.sha(p)==rec['sha256']
            with np.load(p) as z:
                assert set(z.files)==set(rec['replace'])
                for a in z.files:views[a]=(torch.from_numpy(z[a].copy()),views[a][1])
        if ds=='ADHD-200':apply_uniform(key,views)
        if ds=='YaleNeuroConnect':
            runs={n:{re.search(r'run-(\d+)',p)[1]:p for p,ok in f.get(pid,{}).items() if ok=='included'} for n,f in manifests.items()}
            common=sorted(set.intersection(*(set(g) for g in runs.values())))
            if not common:continue
            for n,g in runs.items():
                a='Shen'+str(n);fc=np.tanh(np.loadtxt(g[common[0]])).astype('float32');np.fill_diagonal(fc,1.)
                views[a]=(torch.from_numpy(fc),views[a][1])
        yield '217',ds,key,views

def unit(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm==0):raise ValueError('undefined cosine')
    return x/norm

def hits(s):
    diag=np.diag(s)[:,None];higher=(s>diag).sum(1);equal=(s==diag).sum(1)
    return [float(np.clip((min(k,len(s))-higher)/equal,0,1).mean()) for k in (1,5)]

def encode(name,ckpath):
    ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    assert len(ck['history'])==10 and ck['binding'][-1]==name
    model=Model(ck['config'],'M5').eval()
    model.load_state_dict({k[6:]:v for k,v in ck['model'].items() if k.startswith('model.')})
    data=defaultdict(dict);dist=defaultdict(list);rows=[]
    with torch.inference_mode():
        for panel,ds,key,vs in panels():
            for a,(x,xyz) in vs.items():
                cell=ds+'/'+a
                graph=prepare(x,torch.zeros_like(x,dtype=torch.bool),xyz,[e.membership(cell,s,False) for s in e.B],'M5').fine
                branch=model.encoder.input
                h=torch.cat([branch.statistics(graph.x[:,:-3]),branch.position(graph.x[:,-3:])],1)
                batch=graph.edge_index.new_zeros(len(x))
                for layer,norm in zip(model.encoder.layers,model.encoder.norms):h=norm(layer(h,graph.edge_index,batch,edge_attr=graph.edge_attr))
                m=torch.cat([e.membership(cell,s,False) for s in ('Schaefer100','TianS1')],1)
                mass=m.sum(0);v=(m.T@h)/torch.where(mass>0,mass,1)[:,None]
                data[panel,ds,a][key]=v.flatten().numpy()
    for panel,ds in sorted({k[:2] for k in data}):
        for a,b in itertools.combinations(sorted(k[2] for k in data if k[:2]==(panel,ds)),2):
            av,bv=data[panel,ds,a],data[panel,ds,b];keys=sorted(av.keys()&bv.keys())
            if not keys:continue
            x,y=(np.stack([m[k] for k in keys]).astype(float) for m in (av,bv))
            score=unit(x)@unit(y).T
            for k,l in zip(keys,2-2*np.clip(score.diagonal(),-1,1)):dist[panel,k].append(l)
            for mode in ('raw','centered'):
                if mode=='centered' and len(keys)<2:continue
                sim=score if mode=='raw' else unit(x-x.mean(0))@unit(y-y.mean(0)).T
                for src,dst,s in [(a,b,sim),(b,a,sim.T)]:
                    h1,h5=hits(s);rows.append(dict(panel=panel,dataset=ds,source=src,target=dst,mode=mode,n=len(keys),top1=h1,top5=h5,chance1=1/len(keys),chance5=min(5,len(keys))/len(keys)))
    pts=[(p,k,np.mean(v)) for (p,k),v in sorted(dist.items())]
    assert sum(p=='72' for p,k,v in pts)==72 and any(p=='217' for p,k,v in pts)
    d=ROOT/name;d.mkdir(exist_ok=True,parents=True)
    np.savez(d/'alignment.private.npz',panel=[p for p,k,v in pts],keys=[k for p,k,v in pts],loss=[v for p,k,v in pts])
    e.dump(d/'heldout_retrieval.json',dict(checkpoint_sha256=e.sha(ckpath),adhd_uniform_manifest=UNIFORM_INDEX_SHA,retrieval=rows,coverage={p:sum(q==p for q,k,v in pts) for p in ('72','217')}))

def paired(a,b):
    with np.load(ROOT/a/'alignment.private.npz') as x,np.load(ROOT/b/'alignment.private.npz') as y:
        for k in ('keys','panel'):np.testing.assert_array_equal(x[k],y[k])
        diff=y['loss']-x['loss'];panel=x['panel']
    rng=np.random.default_rng(11);total=np.zeros(10000);out={}
    for p in ('72','217'):
        v=diff[panel==p];boot=v[rng.integers(len(v),size=(10000,len(v)))].mean(1);total+=len(v)*boot
        out[p]=[float(v.mean()),*np.percentile(boot,[2.5,97.5]).tolist()]
    out['pooled']=[float(diff.mean()),*np.percentile(total/len(diff),[2.5,97.5]).tolist()]
    e.dump(ROOT/a/('heldout_vs_'+b+'.json'),dict(revision=1,positive_is_improvement=True,paired=out,pass1=out['pooled'][1]>0))

if __name__=='__main__':
    import sys
    if sys.argv[1]=='encode':encode(sys.argv[2],Path(sys.argv[3]))
    elif sys.argv[1]=='pairs':paired(*sys.argv[2:])
    else:
        c=defaultdict(int)
        for panel,ds,k,vs in panels():c[panel+'/'+ds]+=1
        print(json.dumps(c))
