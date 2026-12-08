"""Native readouts. Run on a private host with one CPU BLAS thread."""
import os,sys,time,json,hashlib
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
D=Path(__file__).resolve().parent
T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
import dev20_h1 as h
import dev20_features as f
if str(T).startswith('/root/'):
    f.setup_runtime()
else:
    from school_e20_readouts import runtime,RUNTIME,TASK6
    runtime(); f.RUNTIME,f.ORIGINAL=RUNTIME,TASK6
    f.MAP_DIR=RUNTIME/'runs/arch25/task5/a0/whole-AAL116-1'
sys.path.insert(0,str(T))
from v2_model import V2,inputs,legacy
from formal_bn import FormalBN
from school_v2_probes import make_model
torch.set_num_threads(1)

def auc(y,p,sites):
    parts=[(y[sites==s],p[sites==s]) for s in np.unique(sites)]
    weights=[int(sum(a==0))*int(sum(a==1)) for a,b in parts]
    return sum(w*roc_auc_score(a,b) for (a,b),w in zip(parts,weights) if w)/sum(weights)

def fit(K,y,site,fold,keys,groups,available):
    oof=np.full(len(y),np.nan);inner=np.full((5,len(y)),np.nan);logs=[]
    for k in range(5):
        train=np.flatnonzero(fold!=k);test=np.flatnonzero(fold==k)
        probs={c:np.full(len(y),np.nan) for c in h.CS}
        for i,(a,b) in enumerate(h.inner_partition(train,y,groups)+[(train,test)]):
            a=a[available[a]];b=b[available[b]]
            if i==3:
                best=max(h.CS,key=lambda c:auc(y[a],probs[c][a],site[a]));inner[k,a]=probs[best][a]
            gram=K[np.ix_(a,a)];mu=gram.mean(0);gram=gram-mu-mu[:,None]+mu.mean()
            cross=K[np.ix_(b,a)];cross=cross-mu-cross.mean(1)[:,None]+mu.mean()
            scale=gram.trace()/len(a);eig,u=np.linalg.eigh(gram/scale)
            keep=eig>max(1,eig[-1])*1e-12;root=eig[keep]**.5
            x=u[:,keep]*root;z=cross/scale@u[:,keep]/root
            for c in ([best] if i==3 else h.CS):
                lr=LogisticRegression(class_weight='balanced',solver='newton-cholesky',C=c,max_iter=2000,tol=1e-8).fit(x,y[a])
                p=lr.predict_proba(z)[:,1];(oof if i==3 else probs[c])[b]=p
                logs.append(dict(fold=k,split=i,C=c,train=h.metrics(y[a],lr.predict_proba(x)[:,1],.5),eval=h.metrics(y[b],p,.5)))
    return oof,inner,logs

def run(folder,mode):
    job=folder/'development'; cfg=h.read(folder/'done.json')['config']
    ck=folder/'epoch_020.pt';sha=f.digest(ck)
    variant=cfg.get('variant')
    if variant:
        assert h.read(folder/'done.json')['epoch']==20
        manifest=(T.parent/'task6-dev20-full/manifest.json' if str(T).startswith('/root/') else TASK6/'dev20-heads/manifest.json')
        assert f.digest(manifest)=='39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66'
        job.mkdir(exist_ok=True)
        if not (job/'manifest.json').exists():os.link(manifest,job/'manifest.json')
    else:assert h.read(job/'complete.json')['checkpoint']==sha
    torch.manual_seed(11);arm=cfg['arm']
    model=V2(arm) if arm=='noSim' else make_model(arm) if arm=='pretrain-1L' else FormalBN(arm,'region')
    if variant in ('R1','R2'):
        from residual import ResidualModel
        model=ResidualModel(variant)
    elif variant=='K1':
        sys.path.insert(0,str(D.parent/'task7-k'))
        from proto import K1
        model=K1()
    elif variant=='D0':
        from depth import D0
        model=D0()
    if mode!='random':model.load_state_dict(torch.load(ck,map_location='cpu',mmap=True,weights_only=False)['model'])
    else:assert cfg['seed']==11 and arm=='full'
    model.eval().requires_grad_(False)
    dest=D/'native-results'/sha/mode;dest.mkdir(parents=True,exist_ok=True)
    for task in ('ucla','adhd','asd'):
        if (dest/(task+'.json')).exists():continue
        _,rows=h.roster(job,task,False);source,_=f.approved_rows(job,task);sites=h.read(T/'sites.private.json')
        pairs=[(r,v) for r,v in zip(rows,source) if task!='adhd' or sites[r['key']] in ('PKU','KKI')]
        keys=np.array([r['key'] for r,v in pairs]);groups=np.array([r.get('group') or r['key'] for r,v in pairs])
        y=np.array([r['y'] for r,v in pairs]);fold=np.array([r['fold'] for r,v in pairs])
        site=np.array([sites[k] if task=='adhd' else 'all' for k in keys])
        atlases=sorted({a for r,v in pairs for a in r['atlases']})
        kinds=['native'] if mode=='random' else ['native','raw']
        banks={k:{} for k in kinds}
        for atlas in atlases:
            av=np.array([atlas in r['atlases'] for r,v in pairs]);ix=np.flatnonzero(av)
            feats={k:[] for k in kinds};seen=set()
            for i in ix:
                r,s=pairs[i];assert r['key']==s['dataset']+'/'+s['id']
                a,fc,xyz=next(iter(legacy.e.w.views(dict(s,atlases=[atlas]),legacy.e.DATA,seen)))
                assert a==atlas
                view=inputs(s['dataset']+'/'+a,fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)
                with torch.no_grad():feats['native'].append(model.encode([view])[0].numpy().reshape(-1))
                if 'raw' in feats:feats['raw'].append(fc.numpy()[np.triu_indices(len(fc),1)])
            for kind in kinds:
                x=np.asarray(feats.pop(kind),dtype=float);K=np.zeros((len(y),len(y)));K[np.ix_(ix,ix)]=x@x.T;del x
                banks[kind][atlas]=fit(K,y,site,fold,keys,groups,av)
            h.write(dest/'status.json',dict(task=task,atlas=atlas))
        for kind,b in banks.items():
            out=np.zeros(len(y));p=np.nanmean([v[0] for v in b.values()],axis=0);ranks=[]
            for k in range(5):
                common=np.logical_and.reduce([np.isfinite(v[1][k]) for v in b.values()])
                order=sorted(atlases,key=lambda a:-auc(y[common],b[a][1][k,common],site[common]))
                ranks.append(order)
                for i in np.flatnonzero(fold==k):out[i]=next(b[a][0][i] for a in order if np.isfinite(b[a][0][i]))
            avg=lambda v:np.mean([auc(y[fold==k],v[fold==k],site[fold==k]) for k in range(5)])
            h.write(dest/(task+'-'+kind+'.private.json'),dict(keys=keys.tolist(),fold=fold.tolist(),y=y.tolist(),sites=site.tolist(),p=out.tolist(),P=p.tolist(),history={a:v[2] for a,v in b.items()}))
            h.write(dest/(task+'-'+kind+'-summary.json'),dict(n=len(y),rank=ranks,AUROC=avg(out),P=avg(p)))
        h.write(dest/(task+'.json'),dict(complete=True))
    h.write(dest/'done.json',dict(complete=True))

if __name__=='__main__':
    import fcntl
    mode=sys.argv[1]
    lock=(D/(mode+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        if mode=='new':
            for pattern in ('R*/train-residual-v2/done.json','D0/train/done.json'):
                for done in D.glob(pattern):
                    sha=f.digest(done.parent/'epoch_020.pt')
                    if not (D/'native-results'/sha/mode/'done.json').exists():run(done.parent,mode)
            time.sleep(60);continue
        for done in sorted((T/'train/design-region-v1/design-clean/stable').glob('*/tanh/*/development/complete.json')):
            folder=done.parents[1]
            if mode=='random' and (folder.parent.parent.name!='seed-11' or folder.name!='full-b16-w0.1'):continue
            sha=h.read(done)['checkpoint']
            if not (D/'native-results'/sha/mode/'done.json').exists():run(folder,mode)
        if mode=='random':break
        time.sleep(60)
