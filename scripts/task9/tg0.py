"""CPU-only task 12. Fit every supervised transform inside the corresponding split."""
import hashlib,json,os,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(R/'task7-j'),str(R/'task7-stable')]
from native import h,f,T,FormalBN,torch,legacy,inputs,auc
from v2_train import Clean
from v2_release import GEOMETRY
O=D/'tg0-lw'
O.mkdir(exist_ok=True)
base=T/'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1'
tsdir=R/'task10/series'
tsidx=h.read(R/'task10/index.private.json')
extra=h.read(O/'sources.private.json') if (O/'sources.private.json').exists() else {}
exec('def boot('+(D/'evaluate.py').read_text().split('def boot(',1)[1].split('with torch.inference_mode():',1)[0])

def loadts(path,n):
    x=np.load(path,allow_pickle=False)
    if x.ndim!=2 or n not in x.shape:return None
    if x.shape[1]!=n:x=x.T
    if not np.isfinite(x).all() or not (x.std(0)>0).all():return None
    return StandardScaler().fit_transform(x)

def spectral(m,fn):
    w,v=np.linalg.eigh(m)
    return (v*fn(w))@v.T
def whiten(m):
    return spectral(m,lambda w:np.maximum(w,1e-12)**-.5)
def reference(cov):
    m=cov.mean(0)
    for _ in range(25):
        inv=whiten(m)
        drift=sum(spectral(inv@x@inv,np.log) for x in cov)/len(cov)
        if np.linalg.norm(drift)/np.sqrt(len(m))<1e-6:break
        half=spectral(m,np.sqrt);m=half@spectral(drift,np.exp)@half
    return whiten(m)
def tangent(cov,inv):
    upper=np.triu_indices(cov.shape[1],1)
    return np.stack([spectral(inv@x@inv,np.log)[upper] for x in cov])
def make_reference(atlas):
    n={'AAL116':116,'CC200':200,'Power264':264}[atlas]
    data=Clean();data.use_double_holdout('Clean',design=True)
    assert len(data.train)==3717 and not set(data.train)&set(data.validation)
    cov=[];alpha=[]
    for k in data.train:
        if atlas not in data.rows[k]['atlases']:continue
        paths=tsidx.get(k,{}).get(atlas,[])
        if paths:
            estimates=[LedoitWolf().fit(loadts(tsdir/p,n)) for p in paths]
            cov.append(np.mean([v.covariance_ for v in estimates],axis=0))
            alpha.extend(v.shrinkage_ for v in estimates)

    med=float(np.median(alpha))
    count=len(cov)

    inv=reference(np.array(cov))
    np.savez(O/(atlas+'-reference.tmp.npz'),inv=inv,alpha=med,people=len(cov),observed=count)
    (O/(atlas+'-reference.tmp.npz')).replace(O/(atlas+'-reference.npz'))

def fitcolumns(task):
    rec=h.read(D/'eval/B11'/(task+'.private.json'))
    keys=np.array(rec['keys']);y=np.array(rec['y']);fold=np.array(rec['fold']);site=np.array(rec['site'])
    _,rows=h.roster(base/'development',task,False);src,_=f.approved_rows(base/'development',task)
    lookup={r['key']:s for r,s in zip(rows,src)}
    group_by={r['key']:r.get('group') or r['key'] for r in rows}
    if sys.argv[1]=='subset':
        ats=['AAL116','CC200'] if task=='asd' else ['Power264']
        keep=np.array([any(tsidx.get(k,{}).get(a) for a in ats) for k in keys]);keys,y,fold,site=keys[keep],y[keep],fold[keep],site[keep]
        rec['p']=np.array(rec['p'])[keep]
    groups=keys  # M5 inner partitions use subject keys, keeping published outer folds.
    model=FormalBN('full','region');model.load_state_dict(torch.load(base/'epoch_020.pt',map_location='cpu',mmap=True,weights_only=False)['model'])
    model.eval().requires_grad_(False)
    pred={z:np.full(len(y),np.nan) for z in 'abce'}
    pred['d']=np.array(rec['p']);coverage={};seen=set()
    for atlas in (['AAL116','CC200'] if task=='asd' else ['Power264']):
        ref=np.load(O/(atlas+'-reference.npz'));cov=[];raw=[];hidden=[];ix=[];used=0
        for i,k in enumerate(keys):
            s=lookup[k]
            if atlas not in s['atlases']:continue
            _,fc,xyz=next(iter(legacy.e.w.views(dict(s,atlases=[atlas]),legacy.e.DATA,seen)))
            r=fc.numpy().astype(float)
            path=extra.get(k,{}).get(atlas)
            paths=[tsdir/fn for fn in tsidx.get(k,{}).get(atlas,[])]+(path or [])
            scans=[v for p in paths if (v:=loadts(p,len(r))) is not None]
            if scans:
                upper=np.triu_indices(len(r),1)
                scan=min(scans,key=lambda x:np.max(abs(np.corrcoef(x.T)[upper]-r[upper])))
                raw_r=np.corrcoef(scan.T)
                c=LedoitWolf().fit(scan).covariance_
                used+=1
            else:
                continue
            ix.append(i);cov.append(c);raw.append(raw_r[np.triu_indices(len(r),1)])
            cell=s['dataset']+'/'+atlas
            with torch.inference_mode():
                view=inputs(GEOMETRY.get(cell,cell),fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)
                hidden.append(model.encode([view])[0].numpy().flatten())
        ix=np.array(ix);cov=np.array(cov);raw=np.array(raw);hidden=np.array(hidden)
        fixed=tangent(cov,ref['inv']);coverage[atlas]=dict(n=len(ix),time_series=used,FC_fallback=0)
        grams={z:x@x.T for z,x in [('a',raw),('c',fixed),('h',hidden)]};del hidden
        for k in range(5):
            fulltr=np.flatnonzero(fold!=k);fullte=np.flatnonzero(fold==k)
            local={g:i for i,g in enumerate(ix)}
            tr=np.flatnonzero(fold[ix]!=k)
            oof={z:{c:np.full(len(ix),np.nan) for c in h.CS} for z in 'abce'}
            for j,(g1,g2) in enumerate(h.inner_partition(fulltr,y,groups)+[(fulltr,fullte)]):
                a,b=[np.array([local[i] for i in g if i in local]) for g in (g1,g2)]
                m=reference(cov[a]);v=tangent(cov,m);grams['b']=v@v.T
                def standardized(K):
                    sub=K[np.ix_(a,a)];cross=K[np.ix_(b,a)];mu=sub.mean(0)
                    sub=sub-mu-mu[:,None]+mu.mean();cross=cross-mu-cross.mean(1)[:,None]+mu.mean()
                    scale=sub.trace()/len(a)
                    return sub/scale,cross/scale
                mats={z:standardized(grams[z]) for z in 'abch'}
                mats['e']=tuple((x+v)/2 for x,v in zip(mats['b'],mats['h']))
                for z in 'abce':
                    gram,cross=mats[z];eig,u=np.linalg.eigh(gram);ok=eig>max(1,eig[-1])*1e-12
                    u=u[:,ok];scale=np.sqrt(eig[ok]);x=u*scale;test=(cross@u)/scale
                    cs=h.CS if j<3 else [max(h.CS,key=lambda c:auc(y[ix[tr]],oof[z][c][tr],site[ix[tr]]))]
                    for c in cs:
                        lr=LogisticRegression(C=c,class_weight='balanced',solver='newton-cholesky',max_iter=2000,tol=1e-8).fit(x,y[ix[a]])
                        prob=lr.predict_proba(test)[:,1]
                        if j<3:oof[z][c][b]=prob
                        else:pred[z][ix[b]]=prob
    assert all(np.isfinite(v).all() for v in pred.values()), 'missing real time series for the registered roster'
    def BA(z,ii):
        return np.mean([(pred[z][ii][y[ii]==c]>=.5).mean() if c else (pred[z][ii][y[ii]==0]<.5).mean() for c in (0,1)])
    out={'n':len(keys),'coverage':coverage,'metrics':{},'paired':{}}
    for z in 'abcde':
        val=boot(y,fold,site,[pred[z],pred[z]])
        out['metrics'][z]=dict(auc=val['auc'],acc=val['acc'],ba=np.mean([BA(z,np.flatnonzero(fold==k)) for k in range(5)]))
    for a,b in [('d','b'),('e','d'),('c','b')]:
        out['paired'][a+'-'+b]=boot(y,fold,site,[pred[a],pred[b]])
        rng=np.random.default_rng(11);draw=np.zeros(2000)
        for k in range(5):
            group=np.flatnonzero(fold==k)
            # Preserve fold, site and diagnosis composition in each paired replicate.
            for c in (0,1):
                ids=group[y[group]==c]
                for station in np.unique(site[ids]):
                    ss=ids[site[ids]==station];ii=rng.choice(ss,(2000,len(ss)))
                    diff=((pred[a][ii]>=.5)==c).astype(float)-((pred[b][ii]>=.5)==c)
                    draw+=diff.sum(1)/(10*len(ids))
        out['paired'][a+'-'+b]['ba_ci']=np.quantile(draw,[.025,.975]).tolist()
    result_dir=O/'partial' if sys.argv[1]=='subset' else O
    result_dir.mkdir(exist_ok=True)
    h.write(result_dir/(task+'.private.json'),dict(keys=keys.tolist(),fold=fold.tolist(),y=y.tolist(),pred={k:v.tolist() for k,v in pred.items()}))
    h.write(result_dir/(task+'.json'),out)
if __name__=='__main__':
    if sys.argv[1]=='reference':make_reference(sys.argv[2])
    else:fitcolumns(sys.argv[2])
