"""First-person identity gate for ABIDE-I Glasser379 data preparation (no fitting)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.sparse import csr_matrix


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(base, ab, row_file, sealed_file, out):
    with (base/'abide_person_inventory_20261111/people.private.csv').open(encoding='utf-8-sig') as f:
        people = list(csv.DictReader(f))
    with sealed_file.open() as f:
        sealed = {int(r['participant_id']) for r in csv.DictReader(f, delimiter='\t')}
    assert len(sealed)==210
    full = [r for r in people if r['Glasser360']=='1']
    assert len(full)==504 and all(int(r['SUB_ID']) not in sealed for r in full)
    chosen = min(full, key=lambda r:int(r['SUB_ID']))
    key = chosen['FILE_ID']
    bold_path = ab/'raw/cpac/filt_global/func_preproc'/(key+'_func_preproc.nii.gz')
    mat_path = ab/'fmri/processed_corr_mat_combined_glasser'/(key+'_glasser.npy')
    ts_path = ab/'fmri/processed_ts_glasser'/(key+'_glasser_TS.npy')
    atlas_path = base/'atlas_registry_20261110/official/HCP_Tijhuis2022/Glasser/info/MMP_in_MNI_corr.nii.gz'
    with row_file.open() as f:
        rows = sorted(csv.DictReader(f, delimiter='\t'),key=lambda r:int(r['HCP_row_1based']))
    assert [int(r['HCP_row_1based']) for r in rows]==list(range(1,361))
    perm = np.asarray([int(r['ABIDE_row_1based'])-1 for r in rows])
    assert sorted(perm)==list(range(360))
    codes = np.asarray([int(r['volume_key']) for r in rows])
    assert len(set(codes))==360
    src = nib.load(bold_path)
    labels = np.asarray(resample_from_to(nib.load(atlas_path),(src.shape[:3],src.affine), order=0).dataobj).ravel().astype(int)
    take = np.flatnonzero(np.isin(labels,codes))
    lut = np.zeros(max(codes)+1,dtype=int)
    lut[codes] = np.arange(360)
    ri = lut[labels[take]]
    counts = np.bincount(ri,minlength=360)
    assert np.all(counts>0)
    projector = csr_matrix((1./counts[ri],(ri,take)),shape=(360,labels.size))
    series = projector @ np.asarray(src.dataobj,dtype=np.float32).reshape(-1,src.shape[3])
    old_series = np.load(ts_path)[perm]
    old_fc = np.load(mat_path)[np.ix_(perm,perm)]
    assert series.shape == old_series.shape and np.isfinite(old_fc).all()
    assert np.isfinite(series).all() and np.all(np.ptp(series,axis=1)>0)
    upper = np.triu_indices(360,1)
    old = old_fc[upper]
    new = np.corrcoef(series)[upper]
    replay = np.corrcoef(old_series)[upper]
    temporal = np.asarray([np.corrcoef(x,y)[0,1] for x,y in zip(old_series,series)])
    assert np.allclose(replay,old,rtol=0,atol=1e-5)
    result = {'checked':1,'existing_complete_reference_people':len(full),
              'selection':'smallest numerical ABIDE-I subject ID with a complete historical Glasser360 FC',
              'test_edges':len(old),'frames':src.shape[3],'minimum_person_edge_r_checked':float(np.corrcoef(old,new)[0,1]),
              'max_abs_edge_error':float(np.max(np.abs(new-old))),'mean_abs_edge_error':float(np.mean(np.abs(new-old))),
              'cached_ts_fc_max_abs_edge_error':float(np.max(np.abs(replay-old))),
              'matched_roi_timeseries_median_r':float(np.median(temporal)),
              'identity_atol':1e-5,'identity_rtol':0,'matched':bool(np.allclose(new,old,atol=1e-5,rtol=0)),
              'atlas_sha256':fingerprint(atlas_path),'row_table_sha256':fingerprint(row_file),'sealed_roster_sha256':fingerprint(sealed_file)}
    out.mkdir(exist_ok=True,parents=True)
    (out/'first_person.private.json').write_text(json.dumps({'FILE_ID':key,'SUB_ID':chosen['SUB_ID'],**result},indent=2)+'\n')
    (out/'abide_cortical_gate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','ab','row_file','sealed_file','out'):
        p.add_argument(name,type=Path)
    check(**vars(p.parse_args()))
