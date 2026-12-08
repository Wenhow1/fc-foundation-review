"""Server-private raw HCP FC extraction and nested ridge evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from sklearn.model_selection import StratifiedKFold

BASE=Path('/data2/project-user/neurostorm_2d/fc_foundation')
META=Path('/data/data_repo/FC_dataset/HCP/meta/HCP_metadata.csv')
TARGETS=('ListSort_AgeAdj','Dexterity_AgeAdj')
ALPHAS=np.array([.1,1,10,100,1000,10000])


def rows(path, sep=','):
    with path.open(encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle,delimiter=sep))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prep(out):
    root=BASE/'hcp_qc_20261110/reports'
    pref={r['subject_id']:r['scan_directory'] for r in rows(root/'eligible_subject_manifest.tsv','\t') if r['dataset_id']=='A01'}
    chosen={}
    all_ids=set()
    with (root/'matrix_checks.jsonl').open() as handle:
        for line in handle:
            r=json.loads(line)
            if r['dataset_id']!='A01':
                continue
            sid=r['subject_id']
            all_ids.add(sid)
            if r['atlas']!='GlasserFreesurfer' or not r['numeric_candidate'] or not r['labels_match']:
                continue
            rank=(r['scan_directory']!=pref.get(sid),r['scan_directory'],r['txt_path'])
            if sid not in chosen or rank<chosen[sid]:
                chosen[sid]=rank
    meta={r['Subject']:r for r in rows(META)}
    ids=sorted(set(chosen)&set(meta))
    ids=[s for s in ids if meta[s]['Age'].strip() and meta[s]['Gender'].strip()]
    path=out/'cortical_rows.tsv'
    assert sha(path)=='f0816e1ab8152fe0f3528260f6cc4ce573d477a6126576959e4f9e4e886da310'
    table=sorted(rows(path,'\t'),key=lambda r:int(r['ABIDE_row_1based']))
    order=np.array([int(r['HCP_row_1based'])-1 for r in table])
    assert len(set(order))==360 and min(order)>=0 and max(order)<379
    z=np.lib.format.open_memmap(out/'Z.private.npy',mode='w+',dtype=np.float64,shape=(len(ids),360,360))
    for i,s in enumerate(ids):
        a=np.loadtxt(chosen[s][2])
        assert a.shape==(379,379)
        a=a[np.ix_(order,order)]
        assert np.isfinite(a).all() and np.max(np.abs(a))<1.0001
        np.testing.assert_allclose(a,a.T,rtol=0,atol=1e-6)
        np.fill_diagonal(a,0)
        z[i]=np.arctanh(np.clip(a,-.999999,.999999))
    z.flush()
    age=np.array([meta[s]['Age'] for s in ids]); sex=np.array([meta[s]['Gender'] for s in ids])
    c=np.column_stack([np.ones(len(ids))]+[v==level for v in [age,sex] for level in sorted(set(v))[1:]])
    report={'qc_unique_YA':len(all_ids),'valid_Glasser':len(chosen),'joined_with_covariates':len(ids),
            'targets':{},'nonpreferred_scans':sum(chosen[s][0] for s in ids),'family_id_available':False}
    assert 'Family_ID' not in next(iter(meta.values()))
    for name in TARGETS:
        y=np.array([float(meta[s][name]) if meta[s][name].strip() else np.nan for s in ids])
        ix=np.flatnonzero(np.isfinite(y))
        splits=[]
        for rep in range(10):
            for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=2026111400+rep).split(ix,sex[ix])):
                train=ix[tr]
                inner=list(StratifiedKFold(3,shuffle=True,random_state=2026111500+5*rep+f).split(train,sex[train]))
                splits.append(dict(train=train.tolist(),test=ix[te].tolist(),
                                   inner=[[train[a].tolist(),train[b].tolist()] for a,b in inner]))
        splitfile=out/(name+'.splits.private.json')
        splitfile.write_text(json.dumps(splits))
        np.save(out/(name+'.private.npy'),y)
        report['targets'][name]=dict(n=len(ix),missing=len(ids)-len(ix),splits_sha256=sha(splitfile))
    np.save(out/'cov.private.npy',c);np.save(out/'ids.private.npy',ids)
    (out/'cohort.json').write_text(json.dumps(report,indent=2))
    fixed=[]
    for name in ('sleuth_W.tsv','neurosynth_W.tsv'):
        data=rows(out/name,'\t')
        assert [(r['ABIDE_row'],r['ROI'],r['volume_key']) for r in data]==[(r['ABIDE_row_1based'],r['ROI'],r['volume_key']) for r in table]
        fixed.append(np.array([float(r['W']) for r in data]))
    fp=np.array([r['network_name']=='Frontoparietal' for r in table],float)
    assert fp.sum()==50
    fixed.extend([fp/fp.sum(),np.ones(360)/360])
    for tag,w in zip(('sleuth','neurosynth','frontoparietal','uniform'),fixed):
        np.testing.assert_allclose(w.sum(),1);np.save(out/(tag+'.npy'),w)


def prepare_fold(x,y,c,tr,te):
    coef=np.linalg.pinv(c[tr])@np.column_stack([x[tr],y[tr]])
    xt=x[tr]-c[tr]@coef[:,:-1]; xv=x[te]-c[te]@coef[:,:-1]
    yt=y[tr]-c[tr]@coef[:,-1]; yv=y[te]-c[te]@coef[:,-1]
    sd=xt.std(axis=0);sd[sd<1e-12]=1.
    xt/=sd;xv/=sd
    eig,v=eigh(xt.T@xt,check_finite=False,driver='evd')
    pred=(xv@v)@((v.T@(xt.T@yt))[:,None]/(np.maximum(eig,0)[:,None]+ALPHAS))
    return pred,yv


def score(out,tag,x):
    c=np.load(out/'cov.private.npy')
    metrics={}
    for name in TARGETS:
        y=np.load(out/(name+'.private.npy'))
        splits=json.loads((out/(name+'.splits.private.json')).read_text())
        rs=[]; aa=[]
        for split in splits:
            losses=[]
            for tr,te in split['inner']:
                pred,obs=prepare_fold(x,y,c,tr,te)
                losses.append(((obs[:,None]-pred)**2).mean(axis=0))
            best=int(np.mean(losses,axis=0).argmin())
            pred,obs=prepare_fold(x,y,c,split['train'],split['test'])
            rs.append(float(np.corrcoef(obs,pred[:,best])[0,1]));aa.append(float(ALPHAS[best]))
        assert len(rs)==50 and np.isfinite(rs).all()
        metrics[name]=dict(r=float(np.mean(rs)),outer_r=rs,alpha=aa)
    tmp=out/(tag+'.tmp')
    tmp.write_text(json.dumps({'W_sha256':sha(out/(tag+'.npy')),'metrics':metrics},allow_nan=False))
    tmp.replace(out/(tag+'.score.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prep','score']);p.add_argument('tags',nargs='*')
    a=p.parse_args();out=Path.cwd()
    if a.action=='prep':
        prep(out)
    else:
        z=np.load(out/'Z.private.npy',mmap_mode='r')
        for tag in a.tags:
            w=np.load(out/(tag+'.npy'))
            assert w.shape==(360,) and np.isfinite(w).all() and w.min()>=0
            np.testing.assert_allclose(w.sum(),1)
            score(out,tag,z@w)
