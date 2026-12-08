"""Audit only the four task-15 views on the signed task-9 training roster."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.io import loadmat

BASE = Path('/data2/project-user/neurostorm_2d/fc_foundation')
SHARED = Path('/data/data_repo/FC_dataset')
OWN = BASE/'intake_20261110/extracted/A24'
TARGETS = {'SZ_UCLA': {'AAL116', 'Power264'}, 'MS-A12': {'AAL116'}, 'OWN-A24': {'AAL116'}}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def save(p, records):
    with p.open('w') as f:
        writer = csv.DictWriter(f, records[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def own_geometry(ledger, destination):
    order = next(OWN.rglob('AAL_ROI_Order.tsv'))
    template = BASE/'coordinates_templates_20261117/aal.nii.gz'
    assert sha(template)=='40b1edfa68bccf06f608661b79655726f59485498b665bd9bac7f86394d6b9c2'
    records = []
    occupancy = None
    refrows = rows(ledger)
    for i, row in enumerate(rows(order), 1):
        key = int(row['Label in Mask'])
        path = order.parent/'Reslice_detached_AAL'/Path(row['ROI Definition']).name
        assert key == int(path.stem) and i == int(row['Order'])
        img = nib.load(path)
        data = np.asanyarray(img.dataobj)
        assert set(np.unique(data)) == {0, key} and int(img.header['sform_code']) == 4
        if occupancy is None:
            affine = img.affine
            occupancy = np.zeros(img.shape, bool)
            ref = np.asanyarray(resample_from_to(nib.load(template), (img.shape, affine), order=0).dataobj)
            volumes = np.bincount(ref.ravel().astype(int))
        np.testing.assert_array_equal(affine, img.affine)
        mask = data == key
        assert not (occupancy & mask).any()
        occupancy |= mask
        pos = nib.affines.apply_affine(affine, np.argwhere(mask).mean(axis=0))
        size = int(mask.sum())
        counts = np.bincount(ref[mask].astype(int))
        def dice(r):
            k=int(r['label_key'])
            overlap=counts[k] if k<len(counts) else 0
            return 2*overlap/(size+volumes[k])
        # Spatial comparison is independent of mask filename and FC fingerprints.
        candidates=sorted([(dice(r), r) for r in refrows],key=lambda pair:pair[0],reverse=True)
        score, match = candidates[0]
        records.append(dict(fc_row=i, mask_key=key, mask_file=path.name, voxels=int(mask.sum()),
                            x_mm=pos[0],y_mm=pos[1],z_mm=pos[2], reference_best_row=match['fc_row'],
                            reference_best_label=match['label'], dice=score, runner_up_dice=candidates[1][0],
                            mask_sha256=sha(path)))
    assert len(records)==116 and {r['mask_key'] for r in records}==set(range(1,117))
    assert all(int(r['reference_best_row'])==r['mask_key'] for r in records)
    save(destination,records)
    return dict(order_sha256=sha(order), reference_sha256=sha(template), affine=affine.tolist(),
                shape=list(occupancy.shape), reference_distinct=len({r['reference_best_row'] for r in records}),
                same_numeric_position=sum(i==r['mask_key'] for i,r in enumerate(records,1)),
                min_dice=min(r['dice'] for r in records))


def rank_check(mapping):
    """Same exclusions as task 11. Only the crosswalk from the masks sets the permutation."""
    source=BASE/'v2_rows_20261118/work/group_means.npz'
    with np.load(source) as means:
        own=means['OWN-A24/AAL116']
        other=means['ABIDE-I/AAL116']
    order=np.argsort([int(r['reference_best_row']) for r in rows(mapping)])
    out={}
    for name, matrix in [('original',own),('source_mapped',own[np.ix_(order,order)])]:
        ranks=[]
        hits=0
        for i,line in enumerate(matrix):
            keep=np.ones_like(other,dtype=bool)
            np.fill_diagonal(keep,False)
            keep[:,i]=False
            a=np.where(keep,line,0.)
            b=np.where(keep,other,0.)
            a=(a-a.sum(1)[:,None]/keep.sum(1)[:,None])*keep
            b=(b-b.sum(1)[:,None]/keep.sum(1)[:,None])*keep
            scores=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
            ranks.append(1+int((scores>scores[i]).sum()))
            hits+=ranks[-1]==1
        out[name]=dict(median_rank=float(np.median(ranks)),top1=hits)
    return out


def compare(r, ms, ms_hashes):
    ds, person, atlas = r['dataset'], r['person_id'], r['atlas']
    p=Path(r['path'])
    n=264 if atlas=='Power264' else 116
    if ds=='SZ_UCLA':
        suffix='' if n==264 else '_aal116'
        root=SHARED/'SZ_UCLA'
        assert p.parent.resolve()==root/('processed_corr_mat'+suffix) and person in p.stem
        ts=root/('processed_ts'+suffix)/(p.stem+'_TS.npy')
        x=np.load(ts)
        fc=np.load(p)
    elif ds=='OWN-A24':
        assert p.resolve().is_relative_to(OWN) and p.name==f'ROICorrelation_{person}.mat'
        ts=p.with_name(f'ROISignals_{person}.mat')
        x=loadmat(ts)['ROISignals'].T
        fc=loadmat(p)['ROICorrelation']
    else:
        assert p.parent.resolve()==SHARED/'individual_standard/A12/source/p2kj7/FC' and p.stem.split('_')[0]==person
        ts=ms/p.name
        if not ts.is_file(): return None
        assert sha(ts)==ms_hashes[p.name]
        x=np.loadtxt(ts,delimiter=',')
        fc=np.loadtxt(p,delimiter=',')
    assert x.shape[0]==n and fc.shape==(n,n) and np.isfinite(x).all() and np.isfinite(fc).all()
    pred=np.corrcoef(x)
    ii=np.triu_indices(n,1)
    row_r=[np.corrcoef(np.delete(pred[i],i),np.delete(fc[i],i))[0,1] for i in range(n)]
    delta=np.abs(pred-fc)
    assert np.isfinite(row_r).all()
    return dict(dataset=ds,atlas=atlas,id=person,frames=x.shape[1],row_median=float(np.median(row_r)),
                edge_r=np.corrcoef(pred[ii],fc[ii])[0,1],max_error=delta.max(),edge_MAE=delta[ii].mean(), max_edge_error=delta[ii].max(),
                diag_min=float(fc.diagonal().min()), diag_max=float(fc.diagonal().max()),
                fc_sha256=sha(p),ts_sha256=sha(ts))


def run(args):
    manifest=BASE/'corpus_geometry_audit_20261117/corpus/views.private.tsv'
    index=BASE/'corpus_v2_reader_20261117/cache/index.private.json'
    assert sha(manifest)=='200d5b87558d637fa7833322c522aedb5cb4a3047fdc52e5d30355b664bb29ed'
    assert sha(index)=='e11b5a6e582bd548896ea5a24d94da3eabda4d586625e45d5e298c6bb688082c'
    allowed={(r['dataset'],r['id'],a) for r in json.loads(index.read_text()) if r['dataset'] in TARGETS
             for a in r['atlases'] if a in TARGETS[r['dataset']]}
    results=[]
    summary=[]
    hashes=json.loads((args.ms/'hashes.json').read_text())
    for r in rows(manifest):
        if (r['dataset'],r['person_id'],r['atlas']) in allowed:
            rec=compare(r,args.ms,hashes)
            if rec: results.append(rec)
    save(args.private,results)
    for ds, atlases in TARGETS.items():
        for atlas in sorted(atlases):
            sample=[r for r in results if (r['dataset'],r['atlas'])==(ds,atlas)]
            assert len(sample)>=20 and len({r['id'] for r in sample})==len(sample)
            summary.append(dict(dataset=ds,atlas=atlas,eligible=sum((d,a)==(ds,atlas) for d,_,a in allowed),
                                checked=len(sample),pass_099=sum(r['row_median']>=.99 for r in sample),
                                min_person_median=min(r['row_median'] for r in sample),
                                min_upper_triangle_r=min(r['edge_r'] for r in sample),
                                max_abs_element_error=max(r['max_error'] for r in sample),
                                max_abs_edge_error=max(r['max_edge_error'] for r in sample),
                                diagonal_min=min(r['diag_min'] for r in sample),diagonal_max=max(r['diag_max'] for r in sample),
                                max_person_edge_MAE=max(r['edge_MAE'] for r in sample)))
    save(args.out/'replay.tsv',summary)
    geometry=own_geometry(args.ledger,args.coordinates)
    (args.out/'receipt.json').write_text(json.dumps(dict(manifest_sha256=sha(manifest),index_sha256=sha(index),
         private_replay_sha256=sha(args.private), own_geometry=geometry, fingerprint_recheck=rank_check(args.coordinates)),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('ms','private','out','ledger','coordinates'):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
