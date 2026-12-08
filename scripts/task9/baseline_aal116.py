"""Same-roster, standard AAL116 baselines, with independent external scoring."""
import fcntl
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'external16'))

from run import atlas_fc, cohorts, fit_final, from_gram, match_scan
from protocol import read, write
from metrics import balanced_indices, evaluate_indices
from seed12_metrics import task_metrics
from native import fit as native_lr, auc, h
from tg0 import loadts, reference, tangent

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression

OUT=D/'baseline-aal116'
ENDPOINTS=(('dev','asd'),('dev','adhd'),('dev','ucla'),('external','asd'),
           ('external','adhd'),('external','nyu'),('external','ucla'))
ATLAS='AAL116'
METHODS=('Pearson','Tangent')
TRI=np.triu_indices(116,1)


def status(state, **info):
    write(OUT/'status.json',dict(state=state,time=int(time.time()),**info))


def coverage(dev, ext, index):
    result={}
    for scope,task in ENDPOINTS:
        rows=(dev if scope=='dev' else ext)[task]
        atlases=[index[r['key']]['atlases'] if 'series' not in r else ('Power264',) for r in rows]
        n=sum(ATLAS in a for a in atlases)
        spheres=sum('AAL116sphere' in a for a in atlases)
        result[f'{scope}-{task}']=dict(n=len(rows),aal116=n,aal116sphere=spheres,
                                      state='ready' if n==len(rows) else 'missing_standard_aal116')
    return result


def asd_development_cache():
    source=D/'task18'
    audit=read(source/'provenance.json')
    assert audit['passed'] and audit['atlas']['AAL116']['counts']['match']==757
    rows=read(source/'source-school.private.json')['rows']
    return {key:source/'roi-private'/'aal'/(r['file']+'.1D') for key,r in rows.items()}


def features(rows, scope, task, index, source):
    seen=set()
    scans=[]
    raw=[]
    cov=[]
    max_difference=0.
    local=asd_development_cache() if scope=='dev' else {}
    for i,row in enumerate(rows):
        _,fc,_=atlas_fc(row,ATLAS,index,seen,None)
        fc=fc.numpy().astype(np.float64)
        if scope=='dev':
            x=np.loadtxt(local[row['key']])
            options=[x]
        else:
            files=source['sources'].get(row['key'],{}).get(ATLAS,[])
            options=[x for p in files if (x:=loadts(D/'external16/diseases'/p,116)) is not None]
        matched, difference=match_scan(options,fc,False)
        if len(matched)!=1:
            continue
        raw.append(fc[TRI])
        x=matched[0]
        x=(x-x.mean(0))/x.std(0)
        assert x.shape[1]==116 and np.isfinite(x).all()
        cov.append(LedoitWolf().fit(x).covariance_)
        scans.append(i)
        max_difference=max(max_difference,difference)
        if (i+1)%100==0:
            status('coverage',scope=scope,task=task,done=i+1,total=len(rows))
    report=dict(n=len(rows),time_series=len(scans),max_abs_pearson_error=max_difference)
    write(OUT/f'{scope}-{task}-audit.json',report)
    if len(scans)!=len(rows):
        raise ValueError(f'Incomplete standard AAL116 scans: {scope} {task} {len(scans)}/{len(rows)}')
    return np.array(raw),np.array(cov),report


def athena_features(rows, task, index):
    root=OUT/'athena'
    manifest=read(root/'manifest.private.json')
    assert manifest['atlas_sha256']=='40b1edfa68bccf06f608661b79655726f59485498b665bd9bac7f86394d6b9c2'
    raw=[]
    cov=[]
    pools=0
    high=0.
    failures=0
    for row in rows:
        _,fc,_=atlas_fc(row,'Power264',index,set(),None)
        candidates=[]
        for name in manifest['rows'].get(row['key'],[]):
            assert Path(name).name==name
            with np.load(root/name,allow_pickle=False) as z:
                a,p=z['aal'],z['power']
            if a.shape[1]==116 and p.shape==(len(a),264) and (p.std(0)>0).all():
                candidates.append((a,p))
        power=[z[1] for z in candidates]
        matched,error=match_scan(power,fc.numpy(),True)
        if not matched:
            failures+=1
            continue
        high=max(high,error)
        pools+=len(matched)>1
        use={id(p) for p in matched}
        selected=[x for x,p in candidates if id(p) in use]
        r=np.stack([np.corrcoef(x.T)[TRI] for x in selected])
        raw.append(r[0] if len(r)==1 else np.tanh(np.arctanh(np.clip(r,-1+1e-15,1-1e-15)).mean(0)))
        standardized=[(x-x.mean(0))/x.std(0) for x in selected]
        cov.append(np.stack([LedoitWolf().fit(x).covariance_ for x in standardized]).mean(0))
    audit=dict(n=len(rows),time_series=len(raw),missing_scans=failures,matched_fisher_pool=pools,
               max_abs_power_pearson_replay_error=high,atlas_sha256=manifest['atlas_sha256'])
    return np.array(raw),np.array(cov),audit


def fit_tangent_dev(cov,y,sites,fold,keys,task):
    probabilities=np.full(len(y),np.nan)
    logs=[]
    for outer in range(5):
        train=np.flatnonzero(fold!=outer)
        test=np.flatnonzero(fold==outer)
        trial={c:np.full(len(y),np.nan) for c in h.CS}
        for j,(a,b) in enumerate(h.inner_partition(train,y,keys)+[(train,test)]):
            status('fitting',scope='dev',task=task,method='Tangent',fold=outer+1,inner=j+1)
            inv=reference(cov[a])
            features=tangent(cov[np.r_[a,b]],inv)
            tx=features[:len(a)]
            vx=features[len(a):]
            fit,score=from_gram(tx@tx.T,vx@tx.T)
            cs=h.CS if j<3 else (max(h.CS,key=lambda c:auc(y[train],trial[c][train],sites[train])),)
            for c in cs:
                lr=LogisticRegression(C=c,class_weight='balanced',solver='newton-cholesky',
                                      max_iter=2000,tol=1e-8).fit(fit,y[a])
                p=lr.predict_proba(score)[:,1]
                (trial[c] if j<3 else probabilities)[b]=p
                logs.append(dict(fold=outer,split=j,C=c,train=h.metrics(y[a],lr.predict_proba(fit)[:,1],.5),
                                 eval=h.metrics(y[b],p,.5)))
    assert np.isfinite(probabilities).all()
    return probabilities,logs


def record(method,scope,task,rows,p,ref,logs,audit):
    assert all(ref[k]==[r[src] for r in rows] for k,src in (('keys','key'),('y','y')))
    label=ref.get('sites',ref.get('site'))
    if scope=='external' or task=='adhd':
        assert label==[r['site'] for r in rows]
    p=np.array(p)
    assert np.isfinite(p).all() and len(p)==len(rows)
    if scope=='dev':
        assert ref['fold']==[r['fold'] for r in rows]
        a=task_metrics(ref,p)
        b=task_metrics(ref,ref['p'])
        versions={'dev':(len(p),a,b)}
    else:
        y=np.array(ref['y'])
        preds={'new':p,'native':np.array(ref['p'])}
        one=evaluate_indices(y,preds,np.arange(len(p))[None,:])
        ii=balanced_indices(y)
        versions={'original':(len(p),one['new'][0],one['native'][0])}
        if ii.shape[1]==len(p):
            versions['balanced']=versions['original']
        else:
            balanced=evaluate_indices(y,preds,ii)
            versions['balanced']=(ii.shape[1],balanced['new'].mean(0),balanced['native'].mean(0))
    stem=f'{scope}-{task}-{method}'
    write(OUT/'private'/f'{stem}.json',dict(keys=ref['keys'],y=ref['y'],sites=label,fold=ref.get('fold'),
          atlas=ATLAS,method=method,threshold=.5,p=p.tolist(),fit=logs))
    result={}
    for version,(n,a,b) in versions.items():
        result[version]=dict(n=n,metrics=a.tolist(),native=b.tolist(),delta=(a-b).tolist())
    write(OUT/f'{stem}.json',dict(result=result,source=audit,completed=int(time.time())))


def worker():
    status('coverage')
    dev,ext,index,source=cohorts()
    available=coverage(dev,ext,index)
    write(OUT/'coverage.json',available)
    inputs={}
    adhd_endpoints=(('dev','adhd'),('external','adhd'),('external','nyu'))
    if (OUT/'athena'/'manifest.private.json').is_file():
        for scope,task in adhd_endpoints:
            endpoint=f'{scope}-{task}'
            rows=(dev if scope=='dev' else ext)[task]
            status('binding',scope=scope,task=task)
            x,cov,audit=athena_features(rows,task,index)
            write(OUT/f'{endpoint}-audit.json',audit)
            available[endpoint]['aal116']=audit['time_series']
            available[endpoint]['state']='ready' if len(x)==len(rows) else 'missing_standard_aal116'
            if len(x)==len(rows):
                inputs[endpoint]=(x,cov,audit)
        if 'dev-adhd' not in inputs:
            for task in ('adhd','nyu'):
                if available[f'external-{task}']['state']=='ready':
                    available[f'external-{task}']['state']='missing_development_roster'
    elif (OUT/'awaiting-adhd.json').is_file():
        for scope,task in adhd_endpoints:
            available[f'{scope}-{task}']['state']='awaiting_athena'
    write(OUT/'coverage.json',available)
    for scope,task in sorted(ENDPOINTS, key=lambda item:item[0], reverse=True):
        endpoint=f'{scope}-{task}'
        if available[endpoint]['state']!='ready':
            continue
        rows=(dev if scope=='dev' else ext)[task]
        if all((OUT/f'{endpoint}-{m}.json').is_file() for m in METHODS):
            continue
        if endpoint not in inputs:
            inputs[endpoint]=features(rows,scope,task,index,source)
        x,cov,audit=inputs[endpoint]
        if scope=='dev':
            status('fitting',scope=scope,task=task,method='Pearson')
            raw=read(D/'task14-r/scores/B11'/f'{task}.private.json')
            geo=read(D/'tg0-lw'/f'{task}.private.json')
            y,site,fold,keys=(np.asarray(raw[k]) for k in ('y','site','fold','keys'))
            assert all(raw[k]==geo[k] for k in ('keys','y','fold'))
            p,_,logs=native_lr(x@x.T,y,site,fold,keys,keys,np.ones(len(y),dtype=bool))
            record('Pearson',scope,task,rows,p,dict(raw,p=raw['p']['raw']),logs,audit)
            p,logs=fit_tangent_dev(cov,y,site,fold,keys,task)
            record('Tangent',scope,task,rows,p,dict(raw,p=geo['pred']['b']),logs,audit)
        else:
            head='adhd' if task=='nyu' else task
            train=dev[head]
            if f'dev-{head}' not in inputs:
                inputs[f'dev-{head}']=features(train,'dev',head,index,source)
            dx,dcov,_=inputs[f'dev-{head}']
            with np.load(D/'tg0-lw/AAL116-reference.npz',allow_pickle=False) as ref:
                inv=ref['inv']
            for method,values in (('Pearson',np.concatenate([dx,x])),
                                  ('Tangent',tangent(np.concatenate([dcov,cov]),inv))):
                status('fitting',scope=scope,task=task,method=method)
                p,c,logs=fit_final(values,train,rows,head=='adhd')
                ref=read(D/'external16/scores'/method/f'{task}.private.json')
                record(method,scope,task,rows,p,ref,dict(C=c,folds=logs),audit)
    status('awaiting_athena' if any(r['state']=='awaiting_athena' for r in available.values())
           else 'complete_available')


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            worker()
        except Exception as e:
            status('failed',reason=str(e) if type(e) is ValueError else type(e).__name__)
            raise
