"""Check 48 matched BOLD frames against shared ABIDE-I time series, without opening FC."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.sparse import csr_matrix

from audit_abide_raw_pair import normalized, projectors

AB = Path('/data/data_repo/FC_dataset/ABIDE')
BASE = Path('/data2/project-user/neurostorm_2d/fc_foundation')
SHARED = {'Glasser360': ('processed_ts_glasser', '_glasser_TS.npy', 360),
          'AAL116': ('processed_aal116', '_TS.npy', 116),
          'Power264': ('processed_ts', '_power_TS.npy', 264)}


def table(path, sep='\t'):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream, delimiter=sep))


def shared_paths(root, atlas):
    folder, suffix, _ = SHARED[atlas]
    return {p.name[:-len(suffix)]: p for p in (root/'fmri'/folder).glob('*' + suffix)}


def roster(repo):
    meta = table(AB/'meta/Phenotypic_V1_0b_preprocessed1.csv', ',')
    deny = {int(r['participant_id']) for r in table(repo/'configs/holdouts/abide_ii_210.tsv')}
    assert len(deny) == 210
    people = {r['FILE_ID']: int(r['SUB_ID']) for r in meta if r['FILE_ID'] != 'no_filename'}
    paths = {atlas: shared_paths(AB, atlas) for atlas in SHARED}
    keys = sorted(paths['Glasser360'])
    assert all(k in people and people[k] == int(k.rsplit('_', 1)[1]) and people[k] not in deny for k in keys)
    assert len({people[k] for k in keys}) == len(keys)
    return people, keys, paths


@lru_cache(maxsize=4)
def reference(shape, affine_bytes, repo):
    mmp = BASE/'atlas_registry_20261110/official/HCP_Tijhuis2022/Glasser/info/MMP_in_MNI_corr.nii.gz'
    glasser, power = projectors(shape, affine_bytes, mmp, repo/'configs/abide_raw_pair/power_2011.csv')
    affine = np.frombuffer(affine_bytes, dtype='float64').reshape(4, 4)
    atlas = nib.load(BASE/'coordinates_templates_20261117/aal.nii.gz')
    labels = np.asarray(resample_from_to(atlas, (shape, affine), order=0).dataobj).ravel()
    keys = np.array([int(r['label_key']) for r in table(repo/'configs/coordinates/ABIDE_AAL116.tsv')])
    pos = np.flatnonzero(np.isin(labels, keys))
    group = np.searchsorted(keys, labels[pos])
    counts = np.bincount(group, minlength=116)
    assert (counts > 0).all()
    aal = csr_matrix((1/counts[group], (group, pos)), shape=(116, labels.size))
    return {'Glasser360': glasser, 'AAL116': aal, 'Power264': power}


def run(repo, out):
    people, keys, paths = roster(repo)
    fixed = BASE/'glasser379_data_20261116/coverage/restored_bold'
    with out.open('w', buffering=1) as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['file_id', 'atlas', 'bold_frames', 'ts_frames', 'same_r', 'shift16_r',
                         'added_row_r_min', 'added_row_r_median', 'added_row_identity_top1'])
        for i, key in enumerate(keys):
            name = key + '_func_preproc.nii.gz'
            source = fixed/name if (fixed/name).is_file() else AB/'raw/cpac/filt_global/func_preproc'/name
            if not source.is_file():
                continue
            img = nib.load(source)
            samples = np.asarray(img.dataobj[..., :48], dtype='float32').reshape(-1, 48)
            refs = reference(img.shape[:3], np.asarray(img.affine, dtype='float64').tobytes(), repo)
            for atlas, projector in refs.items():
                if key not in paths[atlas]:
                    continue
                ts = np.load(paths[atlas][key], mmap_mode='r')
                assert ts.shape[0] == SHARED[atlas][2]
                x = normalized(ts[:, :48])
                y = normalized(projector @ samples)
                subset = [int(r['fc_row'])-1 for r in table(repo/f'configs/coordinates/ABIDE_{atlas}.tsv')
                          if r['tissue'] == 'subcortex']
                # Exclude constant or nonfinite rows when scoring the reference. QC reports them separately.
                good = np.isfinite(ts[:, :48]).all(1) & (np.linalg.norm(x, axis=1) > .5) & (np.linalg.norm(y, axis=1) > .5)
                corr = np.sum(x*y, axis=1)
                shifted = np.sum(x*np.roll(y, 16, axis=1), axis=1)
                valid = [j for j in subset if good[j]]
                match = (np.argmax(x[valid] @ y.T, axis=1) == valid).sum() if valid else 0
                writer.writerow([key, atlas, img.shape[-1], ts.shape[1], np.median(corr[good]),
                                 np.median(shifted[good]), min(corr[valid]) if valid else '',
                                 np.median(corr[valid]) if valid else '', match])
            if (i+1) % 100 == 0:
                print(i+1, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('repo', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    run(a.repo, a.out)
