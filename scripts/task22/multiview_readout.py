"""CPU-only C3ns four-seed readouts with locked development and external panels."""
from concurrent.futures import ProcessPoolExecutor
import fcntl
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D=Path(__file__).resolve().parent
Q=D.parent
sys.path.insert(0,str(Q))

import numpy as np
from common116 import (ATLAS_ORDER, MAP_SHA, atlas_fc, average_views, bind, cohorts, mapping,
                       paired_draws, row_views, task_metrics, torch)
from external16.metrics import balanced_bootstrap, balanced_indices, boot, evaluate_indices, intervals
from external16.protocol import digest, read, write
from task22.multiview_fit import (atlas_dev, atlas_external, external_selection, gram_predict,
                                 endpoint, native_lr, simplex, weighted_dev, weighted_views)
from task22.registry import OUT

SEEDS=range(11,15)
DEV=('asd','adhd','ucla')
EXTERNAL=('asd','adhd','nyu','ucla')
PRIVATE=D/'private'/'multiview19'
STATUS=OUT/'multiview19-progress.json'


def ordered_atlases(rows, index, task):
    present={a for row in rows for a in row_views(row,index)}
    lead=tuple(a for a in ATLAS_ORDER[task] if a in present)
    return (*lead,*sorted(present.difference(lead)))


def public_banks(tag, phase, name, rows, index, sha, atlases):
    folder=Q/'common116'/tag
    present=[row_views(row,index) for row in rows]
    result={}
    for atlas in atlases:
        ix=np.array([i for i,a in enumerate(present) if atlas in a],dtype=int)
        if not len(ix):
            result[atlas]=(ix,np.empty((0,116,1024)),np.empty((0,116),dtype=bool))
            continue
        path=folder/f'{phase}-{name}-{atlas}.npy'
        cells=[rows[i]['key'].split('/')[0]+'/'+atlas for i in ix]
        stamp=dict(checkpoint=sha,keys=[rows[i]['key'] for i in ix],
                   map_sha=sorted({MAP_SHA[cell.replace('/','__')] for cell in cells}))
        assert read(path.with_suffix('.private.json'))==stamp
        values=np.load(path,mmap_mode='r',allow_pickle=False)
        assert values.dtype==np.float64 and values.shape==(len(ix),116,1024)
        result[atlas]=ix,values,np.stack([mapping(cell)[1] for cell in cells])
    return result


def connect_grams(parts, counts):
    grams={}
    available={}
    offsets=np.cumsum([0,*counts[:-1]])
    for atlas in parts[0]:
        blocks=[panel[atlas] for panel in parts]
        ix=np.concatenate([b[0]+off for off,b in zip(offsets,blocks)])
        x=np.concatenate([b[1].reshape(len(b[0]),np.prod(b[1].shape[1:],dtype=int))
                          for b in blocks],axis=0).astype(np.float64,copy=False)
        K=np.zeros((sum(counts),sum(counts)))
        K[np.ix_(ix,ix)]=x@x.T
        grams[atlas]=K
        available[atlas]=np.isin(np.arange(sum(counts)),ix)
    return grams,available


def native_grams(rows,index,model,build,xyz,atlases,save,notify):
    seen=set()
    views=[row_views(row,index) for row in rows]
    grams={}
    available={}
    for atlas in atlases:
        part=save.with_name(save.stem+'-'+atlas+'.npz')
        ix=np.array([i for i,v in enumerate(views) if atlas in v],dtype=int)
        av=np.isin(np.arange(len(rows)),ix)
        if part.is_file():
            with np.load(part,allow_pickle=False) as cached:
                assert np.array_equal(cached['available'],av)
                grams[atlas]=cached['gram']
                available[atlas]=av
            continue
        notify(atlas,0,len(ix))
        x=None
        with torch.inference_mode():
            for j,i in enumerate(ix):
                cell,fc,coords=atlas_fc(rows[i],atlas,index,seen,xyz)
                g=build(cell,fc,coords,torch.zeros_like(fc,dtype=torch.bool),None,False)
                z=model.encode([g])[0].numpy().reshape(-1)
                if x is None:
                    x=np.empty((len(ix),len(z)),dtype=np.float64)
                x[j]=z
                if (j+1)%50==0 or j+1==len(ix):
                    notify(atlas,j+1,len(ix))
        K=np.zeros((len(rows),len(rows)))
        assert x is not None and np.isfinite(x).all()
        K[np.ix_(ix,ix)]=x@x.T
        del x
        grams[atlas]=K
        available[atlas]=av
        temp=part.with_suffix('.next.npz')
        np.savez(temp,gram=K,available=av)
        temp.replace(part)
    return grams,available


def reference(tag, phase, name, rows, sha):
    public=read(Q/'common116'/tag/f'{phase}-{name}.private.json')
    base=Q/'eval'/tag if phase=='dev' else Q/'external16/scores'/tag
    native=read(base/(name+'.private.json'))
    for row in (public,native):
        assert all(row[k]==[r[field] for r in rows] for k,field in (('keys','key'),('y','y')))
        sites=row.get('sites',row.get('site'))
        assert sites==public['sites']
        if phase=='dev':
            assert row['fold']==[r['fold'] for r in rows]
            assert sites==([r['site'] for r in rows] if name=='adhd' else ['all']*len(rows))
        else:
            assert sites==[r['site'] for r in rows]
    assert public['checkpoint']==sha and public['threshold']==.5
    return public['p'],native['p']


def weighted_grams(banks,n):
    result={}
    for w in simplex(banks):
        x=weighted_views(banks,n,w)
        result[w]=x@x.T
    return result


def development(public, native, available, ref, task):
    n=len(ref['y'])
    public_grams,public_available=connect_grams((public,),(n,))
    pred,c=atlas_dev(public_grams,public_available,ref,task)
    pred_native,nc=atlas_dev(native,available,ref,task)
    x=average_views(public,n)
    y,site,fold,keys=(np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    pred['R'],_,r=native_lr(x@x.T,y,site,fold,keys,keys,np.ones(n,dtype=bool))
    del x
    pred['W'],w=weighted_dev(weighted_grams(public,n),ref)
    return {'public':pred,'native':pred_native},dict(public_c=c,native_c=nc,R=r,W=w)


def external(dev, ext, native, available, ref, task, n_test):
    n=len(ref['y'])
    args=(ref,task,n_test)
    g,a=connect_grams((dev,ext),(n,n_test))
    pred,c=atlas_external(g,a,*args)
    pred_native,nc=atlas_external(native,available,*args)
    y,site,fold=(np.asarray(ref[k]) for k in ('y','site','fold'))
    present=np.ones(n,dtype=bool)
    train,test=np.arange(n),np.arange(n,n+n_test)
    # Select the common H1 with signed development folds only.
    ra=average_views(dev,n)
    r_inner=[]
    r_c,_,_=external_selection(ra@ra.T,y,site,fold,present,task,r_inner)
    x=np.concatenate((ra,average_views(ext,n_test)))
    del ra
    r_fit={}
    pred['R']=gram_predict(x@x.T,train,test,y,r_c,r_fit)
    del x
    candidates=[]
    trials=[]
    for weights,gram in weighted_grams(dev,n).items():
        inner=[]
        c_w,_,score=external_selection(gram,y,site,fold,present,task,inner)
        trials.append(dict(weights=weights,inner=inner))
        candidates.append((score,weights,c_w))
    _,w,c_w=max(candidates,key=lambda candidate:candidate[0])
    x=np.concatenate((weighted_views(dev,n,w),weighted_views(ext,n_test,w)))
    w_fit={}
    pred['W']=gram_predict(x@x.T,train,test,y,c_w,w_fit)
    return {'public':pred,'native':pred_native},dict(public_c=c,native_c=nc,
            R=dict(inner=r_inner,final=r_fit),W=dict(weights=w,final=w_fit,trials=trials))


def evaluate_dev(ref, predictions, mask):
    sample={k:np.asarray(v)[mask] for k,v in ref.items()}
    values={m:task_metrics(sample,p[mask]) for m,p in predictions.items()}
    draws={m:paired_draws({**sample,'p':p[mask]},{**sample,'p':predictions['b'][mask]})
           for m,p in predictions.items()}
    return len(sample['y']),values,draws


def evaluate_external(rows, predictions):
    _,dist=boot(rows,predictions)
    y=np.asarray([r['y'] for r in rows])
    ix=balanced_indices(y)
    balanced=evaluate_indices(y,predictions,ix)
    paired=evaluate_indices(y,predictions,balanced_bootstrap(ix))
    return {'original':(len(y),{m:d[0] for m,d in dist.items()},
                        {m:d[1:]-dist['b'][1:] for m,d in dist.items()}),
            'balanced':(ix.shape[1],{m:d.mean(axis=0) for m,d in balanced.items()},
                        {m:d-paired['b'] for m,d in paired.items()})}


def panels(phase, task, rows, ref, pred, public):
    out={}
    for scope,p in pred.items():
        if phase=='external':
            subsets=evaluate_external(rows,p)
        else:
            count=np.zeros(len(rows),dtype=int)
            for ix,_,_ in public.values():
                count[ix]+=1
            subsets={'all':evaluate_dev(ref,p,count>0)}
            if task=='asd':
                assert np.count_nonzero(count==2)==718
                subsets['dual718']=evaluate_dev(ref,p,count==2)
        for subset,record in subsets.items():
            n,values,dist=record
            out[f'{scope}/{subset}']=(n,values,dist)
    return out


def work(seed,phase):
    torch.set_num_threads(1)
    tag=f'C3ns-s{seed}-half'
    folder=PRIVATE/tag
    folder.mkdir(parents=True,exist_ok=True)
    status=folder/f'{phase}-progress.json'
    train,ext,index,_=cohorts()
    model,build,ck,path,_=bind(tag)
    sha=digest(path)
    assert ck['epoch']==20 and len(model.layers)==1 and ck['config']['seed']==seed
    assert read(Q/'eval'/tag/'complete.json')['sha']==sha
    one=next(r for r in train['adhd'] if 'Power264' in row_views(r,index))
    _,_,xyz=atlas_fc(one,'Power264',index,set(),None)
    for name in DEV if phase=='dev' else EXTERNAL:
        output=folder/f'{phase}-{name}'
        if output.with_suffix('.json').is_file():
            continue
        task='adhd' if name=='nyu' else name
        dev=train[task]
        rows=dev if phase=='dev' else ext[name]
        atlases=ordered_atlases(dev,index,task)
        assert all(set(row_views(r,index))<=set(atlases) for r in rows)
        ref={k:[r[field] for r in dev] for k,field in
             [('y','y'),('fold','fold'),('site','site'),('keys','key')]}
        if task!='adhd':
            ref['site']=['all']*len(dev)
        anchors=reference(tag,phase,name,rows,sha)
        pub=public_banks(tag,'dev',task,dev,index,sha,atlases)
        private_path=output.with_suffix('.private.json')
        provenance=dict(keys=[r['key'] for r in rows],checkpoint=sha,by_atlas=list(atlases),
                        y=[r['y'] for r in rows],fold=[r.get('fold') for r in rows])
        reuse=private_path.is_file()
        if reuse:
            cached=read(private_path)
            assert all(cached[k]==v for k,v in provenance.items())
            pred={scope:{k:np.asarray(v) for k,v in p.items()} for scope,p in cached['p'].items()}
            assert {s:set(p) for s,p in pred.items()}=={'public':set('bcRW'),'native':set('bc')}
            assert all(p.shape==(len(rows),) and np.all((p>=0)&(p<=1))
                       for split in pred.values() for p in split.values())
        else:
            write(status,dict(state='native_encoding',name=name))
            joint=dev if phase=='dev' else dev+rows
            grams,available=native_grams(joint,index,model,build,xyz,atlases,
                                         folder/f'{phase}-{name}-{sha[:16]}.npz',
                                         lambda a,n,total:write(status,dict(state='native_encoding',name=name,
                                                                            atlas=a,done=n,total=total)))
            write(status,dict(state='fitting',name=name))
            if phase=='dev':
                pred,logs=development(pub,grams,available,ref,task)
            else:
                other=public_banks(tag,'external',name,rows,index,sha,atlases)
                pred,logs=external(pub,other,grams,available,ref,task,len(rows))
                y=np.asarray(provenance['y'])
                logs['external']={scope:{m:endpoint(y,p) for m,p in saved.items()} for scope,saved in pred.items()}
        for key,anchor in (('b','b'),('R','R')):
            np.testing.assert_allclose(pred['public'][key],anchors[0][anchor],atol=1e-8,rtol=0)
        np.testing.assert_allclose(pred['native']['b'],anchors[1],atol=1e-8,rtol=0)
        if not reuse:
            write(private_path,{**provenance,'selections':logs,
                               'p':{s:{k:v.tolist() for k,v in p.items()} for s,p in pred.items()}})
        write(status,dict(state='summarizing',name=name,reused_predictions=reuse))
        scored=panels(phase,task,rows,ref,pred,pub)
        summary={}
        draws={}
        for panel,(n,values,dist) in scored.items():
            summary[panel]=dict(n=n,metrics={m:v.tolist() for m,v in values.items()},
                                delta={m:(v-values['b']).tolist() for m,v in values.items()},
                                intervals={m:intervals(v) for m,v in dist.items()})
            draws.update({f'{panel}/{m}':arr for m,arr in dist.items()})
        np.savez_compressed(output.with_suffix('.draws.npz'),**draws)
        write(output.with_suffix('.json'),summary)
        for atlas in atlases:
            (folder/f'{phase}-{name}-{sha[:16]}-{atlas}.npz').unlink(missing_ok=True)
    write(status,dict(state='complete'))


def aggregate(phase,names,target):
    results={}
    for name in names:
        suffix=f'{phase}-{name}'
        roots=[PRIVATE/f'C3ns-s{s}-half' for s in SEEDS]
        endpoints=[r/f'{suffix}.json' for r in roots]
        if not all(p.is_file() for p in endpoints):
            continue
        runs=[read(p) for p in endpoints]
        stats={}
        for panel,one in runs[0].items():
            assert all(r[panel]['n']==one['n'] for r in runs)
            metrics={}
            for method in one['metrics']:
                values=np.array([r[panel]['metrics'][method] for r in runs])
                delta=np.array([r[panel]['delta'][method] for r in runs])
                boot=[]
                for r in roots:
                    with np.load(r/f'{suffix}.draws.npz',allow_pickle=False) as z:
                        boot.append(z[f'{panel}/{method}'])
                assert len({a.shape for a in boot})==1
                metrics[method]=dict(mean=values.mean(0).tolist(),sd=values.std(0,ddof=1).tolist(),
                    delta=delta.mean(0).tolist(),ci95=intervals(np.mean(boot,axis=0)))
            stats[panel]=dict(n=one['n'],methods=metrics,seeds=dict(zip(map(str,SEEDS),(r[panel] for r in runs))))
        results[name]=stats
    write(target,results)
    return len(results)


def main():
    os.umask(0o077)
    workers = int(os.environ.get('FC_MULTIVIEW_CPU_WORKERS', '2'))
    if not 1 <= workers <= len(SEEDS):
        raise ValueError('FC_MULTIVIEW_CPU_WORKERS must be between 1 and the number of seeds')
    PRIVATE.mkdir(parents=True,exist_ok=True)
    with (PRIVATE/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for phase,names in (('dev',DEV),('external',EXTERNAL)):
            target=OUT/f'multiview19-{phase}.json'
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures=[pool.submit(work,s,phase) for s in SEEDS]
                while not all(v.done() for v in futures):
                    finished=aggregate(phase,names,target)
                    paths={str(s):PRIVATE/f'C3ns-s{s}-half'/f'{phase}-progress.json' for s in SEEDS}
                    live={seed:read(path) if path.is_file() else {} for seed,path in paths.items()}
                    write(STATUS,dict(state=phase,completed=finished,total=len(names),workers=live))
                    for f in futures:
                        if f.done():
                            f.result()
                    time.sleep(20)
                for f in futures:
                    f.result()
            assert aggregate(phase,names,target)==len(names)
        write(STATUS,dict(state='complete'))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        write(STATUS,dict(state='failed',reason=type(exc).__name__))
        raise
