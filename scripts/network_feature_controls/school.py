"""School CPU feature extraction, task-40 nested probes and paired aggregate output."""
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from cohorts import assign,check_folds,digest,TASKS as SPECS,read_index
from statistics24 import linear,features
from folded_metrics import youden,measure,weights,statcols

FC=Path(os.environ['FC_DATA_ROOT'])
BASE=FC/'network_feature_controls'
TASKS=('asd','adhd','sz_cobre','sz_ucla','sz_pooled')
READ=FC/'coordinate_v2_task17/revision-6ibr87eg'
SCALES={'base':['Yeo7_strict','Yeo17_strict','CAB12'],'fine':['Schaefer100'],'extra':['TianS1','TianS2','TianS3','TianS4','Schaefer200']}


def read(p):return json.loads(p.read_text())
def save(p,**arrays):
    tmp=p.with_suffix('.tmp.npz')
    np.savez(tmp,**arrays);tmp.replace(p)


def task_data(t):
    pub=FC/'task24_downstream/repo/configs/downstream'
    f=FC/'task24_downstream/private'/f'{t}.json'
    spec=read(pub/'freeze.json')[t]
    assert digest(f)==spec['roster_sha256']
    rows=read(f);pos={r['key']:i for i,r in enumerate(rows)}
    folds=[]
    for k in range(5):
        name=f'fold{k}.txt';p=pub/t/name
        assert digest(p)==spec['files'][name]
        folds.append([pos[key] for key in p.read_text().splitlines()])
    check_folds(rows,folds,False)
    return rows,folds


def inputs(t,rows,smoke=False):
    atlas,_,dsets=SPECS[t]
    lookup={r['dataset']+'/'+r['id']:r for r in read_index(READ)}
    patch=FC/'task30_adhd_single/private';fix={}
    if t=='adhd':
        assert digest(patch/'index.json')==read(patch.parent/'source.json')['index_sha256']
        fix=read(patch/'index.json')
        assert len(rows)==543 and len(fix)==114 and set(fix)<={r['key'] for r in rows}
    folder=BASE/'private'/t;folder.mkdir(exist_ok=True,parents=True)
    if (folder/'features.json').exists() and not smoke:return
    means=[];raw=[];mats={}
    for r in rows:
        if smoke and fix and r['key'] not in fix:continue
        rec=lookup[r['key']];ds=rec['dataset'];cell=ds+'/'+atlas
        assert ds in dsets and atlas in rec['atlases']
        path=(READ/rec['cache']).resolve()
        assert path.is_relative_to((READ/'people').resolve()) and digest(path)==rec['sha256']
        with np.load(path) as z:
            assert z['valid_'+atlas].all()
            x=z['fc_'+atlas]
        if r['key'] in fix:
            patchfile=patch/fix[r['key']]['file'];assert digest(patchfile)==fix[r['key']]['sha256']
            x=np.load(patchfile)
        assert np.isfinite(x).all() and np.allclose(x,x.T,atol=1e-5)
        if cell not in mats:
            matrices=[]
            for bank,scales in SCALES.items():
                root=FC/'school_move_3132/ops/task29/inputs'/bank;entry=read(root/'index.json')[cell]
                path=root/entry['file'];assert digest(path)==entry['sha256']
                with np.load(path) as z:matrices.extend(torch.from_numpy(z[s].copy()) for s in scales)
            m=torch.cat(matrices,dim=1);v=torch.ones_like(torch.from_numpy(x));v.fill_diagonal_(0)
            assert m.shape==(len(x),488)
            den=v@m;mats[cell]=(m,torch.where(den>0,den,torch.ones_like(den)))
        m,den=mats[cell]
        raw.append(x[np.triu_indices(len(x),1)])
        fc=torch.from_numpy(x.copy());fc.fill_diagonal_(0)
        means.append(((fc@m)/den).numpy().reshape(-1))
        if smoke:return
    x=np.stack(means);keep=x.min(0)!=x.max(0);x=x[:,keep];u=np.stack(raw)
    for label,arr in [('network',x),('network_raw',np.concatenate((x,u),axis=1))]:
        np.save(folder/(label+'.tmp.npy'),arr);(folder/(label+'.tmp.npy')).replace(folder/(label+'.npy'))
    (folder/'features.json').write_text(json.dumps(dict(width=int(keep.sum()),original_width=keep.size,n=len(x))))


def fit(t):
    rows,folds=task_data(t);inputs(t,rows);y=np.array([r['y'] for r in rows]);d=BASE/'private'/t
    for arm in ('network','network_raw'):
        x=np.load(d/(arm+'.npy'),mmap_mode='r')
        for k,ids in enumerate(folds):
            path=d/f'{arm}_{k}.npz'
            if path.exists():continue
            te=np.asarray(ids);tr=np.setdiff1d(np.arange(len(y)),te)
            subset=[rows[i] for i in tr];splits=assign(subset,3,25);check_folds(subset,splits,False)
            inner=[(np.setdiff1d(tr,tr[v]),tr[v]) for v in splits]
            p,choice=linear(x,y,tr,te,inner,False,False);probs=np.full(len(y),np.nan)
            for a,b in inner:
                u,v=features(x,a,b,False)
                probs[b]=LogisticRegression(C=choice['regularization'],max_iter=1000).fit(u,y[a]).predict_proba(v)[:,1]
            assert np.isfinite(probs[tr]).all()
            save(path,tr=tr,te=te,inner=probs[tr],test=p[:,1])
            print(t,arm,k,flush=True)


def report(t):
    rows,folds=task_data(t);y=np.array([r['y'] for r in rows]);w=weights(len(y));bank={};scores=[];pairs=[]
    for arm in ('V4','raw','network','network_raw'):
        pred=np.full(len(y),np.nan);h=np.zeros(len(y),bool)
        for k,te in enumerate(folds):
            tr=np.setdiff1d(np.arange(len(y)),te)
            dirs=BASE/'private/ref'/t
            ps=([dirs/f'V4_{s}'/f'fold{k}.npz' for s in (11,12,13)] if arm=='V4' else
                [dirs/'raw'/f'fold{k}.npz'] if arm=='raw' else [BASE/'private'/t/f'{arm}_{k}.npz'])
            outs=[];inn=[]
            for path in ps:
                with np.load(path) as z:
                    np.testing.assert_array_equal(z['te'],te);np.testing.assert_array_equal(z['tr'],tr)
                    outs.append(z['test']);inn.append(z['inner'])
            pred[te]=np.mean(outs,axis=0);h[te]=pred[te]>=youden(y[tr],np.mean(inn,axis=0))
        assert np.isfinite(pred).all();bank[arm],_=measure(y,pred,h,w)
        scores.append(dict(task=t,n=len(y),model=arm,**statcols(bank[arm])))
    for a,b in [('V4','network'),('V4','network_raw'),('network','raw')]:
        pairs.append(dict(task=t,n=len(y),model=a,reference=b,**statcols(bank[a]-bank[b])))
    (BASE/'reports'/f'{t}.json').write_text(json.dumps(dict(scores=scores,paired=pairs),allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ['CUDA_VISIBLE_DEVICES']==''
    t=sys.argv[1]
    if t=='summary':
        results=[read(BASE/'reports'/f'{t}.json') for t in TASKS]
        for field in ('scores','paired'):
            rr=[r for result in results for r in result[field]]
            with (BASE/'reports'/f'{field}.tsv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=rr[0],lineterminator='\n',delimiter='\t');writer.writeheader();writer.writerows(rr)
        hits=[r['task'] for r in rr if r['model']=='V4' and r['reference']=='network' and r['AUROC_lo']>0]
        (BASE/'reports/decision.json').write_text(json.dumps(dict(above_zero=hits,encoder_gain=len(hits)>=2)))
    elif len(sys.argv)>2:inputs(t,task_data(t)[0],True)
    else:fit(t);report(t)
