"""Audit the released Task39 bank and construct outcome-blind spatial nulls on registered AAL centers."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
BASE = Path('/data2/project-user/neurostorm_2d/fc_foundation')
BANK = BASE/'task39/bank'
FEATURES = BASE/'task6/dev20-heads'
NULLS = 39
TOL = .05
SIGMAS = (15., 35.)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter='\t'))


def audit():
    domains = read_table(BANK/'domains.tsv')
    assert sha(BANK/'domains.tsv') == sha(HERE/'domains.tsv')
    ledger = read_table(HERE/'ABIDE_AAL116.tsv')
    index = json.loads((HERE/'spatial_index.json').read_text())
    assert index == json.loads((BANK/'index.json').read_text()) and len(index) == 26
    names = [r['domain'] for r in domains]
    assert len(set(names)) == len(names) == 59
    for entry in index.values():
        path = BANK/entry['file']
        assert sha(path) == entry['sha256']
        with np.load(path) as bank:
            assert bank['domains'].tolist() == names
            w = bank['W']
            assert w.shape == (len(bank['labels']),59) and np.isfinite(w).all() and (w>=0).all()
            np.testing.assert_allclose(w.sum(0),1,atol=2e-6)
    with np.load(BANK/index['ABIDE-I/AAL116']['file']) as bank:
        assert bank['labels'].tolist() == [x['label'] for x in ledger]
        assert np.all(np.diff([int(x['label_key']) for x in ledger])>0)
        true = bank['W'].T.astype(float)
    mapping = BASE/'school_move_3132/runs/arch25/task5/a0/whole-AAL116-1/ABIDE-I__AAL116.npy'
    np.testing.assert_array_equal(np.load(mapping), np.eye(116))
    agreement = {row['domain']:row for row in read_table(HERE/'domain_agreement.tsv')}
    r = np.array([float(row['r']) for row in domains])
    audit_rows = []
    for row,actual in zip(domains,r):
        measured = row['reliability']=='voxel_pearson'
        expected = max(0.,float(row['voxel_pearson'])) if measured else min(.5,.5*np.log1p(int(row['document_count']))/np.log1p(1000))
        assert abs(expected-actual)<1e-12
        audit_rows.append(dict(domain=row['domain'],source=row['source'],r=float(actual),
                               rule=row['reliability'],groups=int(agreement[row['domain']]['modeled_groups']),
                               voxel_pearson=float(row['voxel_pearson']) if row['voxel_pearson'] else None))
    xyz=np.array([[float(x[c]) for c in ('x_mm','y_mm','z_mm')] for x in ledger])
    strata=np.array([x['hemisphere']+'_'+x['tissue'] for x in ledger])
    return true,r,xyz,strata,dict(domains=audit_rows,cells=len(index),unique_assets=len({v['file'] for v in index.values()}),
                                 feature_map_sha=sha(mapping),weights_sha=index['ABIDE-I/AAL116']['sha256'])


def graphs(xyz):
    d=cdist(xyz,xyz)
    laps=[]
    for sigma in SIGMAS:
        g=np.exp(-.5*(d/sigma)**2)
        np.fill_diagonal(g,0)
        laps.append(np.diag(g.sum(1))-g)
    return np.array(laps)


def energies(x, lap):
    return np.array([np.einsum('ij,ij->i',x@l,x) for l in lap])


def surrogate(true, lap, strata, seed):
    # Permutations keep each domain's full regional weight distribution within side and tissue.
    rng=np.random.default_rng(seed)
    x=true.copy()
    pairs=np.transpose(np.nonzero(np.triu(strata[:,None]==strata[None,:],1)))
    for stratum in np.unique(strata):
        ix=np.flatnonzero(strata==stratum)
        x[:,ix]=np.take_along_axis(true[:,ix],rng.uniform(size=(len(x),len(ix))).argsort(1),axis=1)
    target=energies(true,lap)
    assert np.min(target)>1e-15
    actual=energies(x,lap)
    lx=np.stack([x@l for l in lap])
    rows=np.arange(len(x))
    for step in range(30000):
        if np.max(np.abs(actual/target-1))<=TOL: break
        i,j=pairs[rng.integers(0,len(pairs),len(x))].T
        change=x[rows,j]-x[rows,i]
        candidate=actual+2*change*(lx[:,rows,i]-lx[:,rows,j])+change**2*(lap[:,i,i]+lap[:,j,j]-2*lap[:,i,j])
        old=actual/target-1
        new=candidate/target-1
        # Freeze accepted maps; fit two scales jointly by same objective.
        keep=(np.max(abs(old),axis=0)>TOL)&(np.sum(new**2,axis=0)<np.sum(old**2,axis=0))
        a,b,rr=i[keep],j[keep],rows[keep]
        lx[:,rr,:] += change[keep,None]*(lap[:,a,:]-lap[:,b,:])
        actual[:,keep]=candidate[:,keep]
        x[rr,a],x[rr,b]=x[rr,b].copy(),x[rr,a].copy()
    error=abs(energies(x,lap)/target-1)
    if error.max()>TOL+1e-10: raise ValueError(('spatial tolerance',seed,float(error.max())))
    for stratum in np.unique(strata):
        ix=strata==stratum
        np.testing.assert_array_equal(np.sort(x[:,ix],axis=1),np.sort(true[:,ix],axis=1))
    corr=np.diag(np.corrcoef(x,true)[:len(x),len(x):])
    assert np.all(np.linalg.norm(x-true,axis=1)>0)
    return x, dict(seed=seed,steps=step,max_relative_error=float(error.max()),median_spatial_correlation=float(np.median(corr)),
                   max_spatial_correlation=float(max(corr)),cross_domain_corr_rms_shift=float(np.mean((np.corrcoef(x)-np.corrcoef(true))**2)**.5))


def prepare():
    true,r,xyz,strata,report=audit()
    lap=graphs(xyz)
    maps=[true]
    receipts=[]
    for i in range(NULLS):
        for retry in range(10):
            try:
                m,rec=surrogate(true,lap,strata,120300+i+retry*1000)
                break
            except ValueError:
                if retry==9:raise
        maps.append(m)
        receipts.append(rec)
    out=HERE/'maps.npz'
    with out.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,maps=np.stack(maps),r=r)
    out.with_suffix('.tmp').replace(out)
    report.update(nulls=receipts,scales_mm=SIGMAS,relative_tolerance=TOL,map_sha=sha(out))
    (HERE/'audit.json').write_text(json.dumps(report,allow_nan=False,indent=2))
    print('audited',len(report['domains']),len(receipts),max(x['max_relative_error'] for x in receipts),flush=True)


if __name__=='__main__':
    prepare()
