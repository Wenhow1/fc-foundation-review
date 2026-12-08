"""Match both FC derivatives to people, time series and a common candidate BOLD run."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

ATLASES = ('Glasser360', 'Power264')
SIZES = (360, 264)
TS = (('processed_ts_glasser', '_glasser_TS.npy'), ('processed_ts', '_power_TS.npy'))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort(run):
    base = run.parent
    prior = base / 'abide_fusion_people5_20261111'
    protocol = read(run / 'protocol.json')
    split = prior / 'folds.private.json'
    from fcfoundation.paths import verify_probe_index
    assert protocol['split_sha256'] == read(prior / 'freeze.json')['split_sha256']
    verify_probe_index(split, prior, 'split_sha256', protocol['split_sha256'])
    people = [r for r in read(split) if len(r['views']) == 5]
    ids = [r['id'] for r in people]
    assert len(set(ids)) == len(people) == protocol['n'] and sum(r['y'] for r in people) == protocol['asd']
    roster = hashlib.sha256(json.dumps([(r['id'], r['fold']) for r in people]).encode()).hexdigest()
    return people, roster, prior


def normalized(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    length = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, length, out=np.zeros_like(x), where=length > 1e-12)


@lru_cache(maxsize=4)
def projectors(shape, affine_bytes, mmp, coordinates):
    affine = np.frombuffer(affine_bytes, dtype=np.float64).reshape(4, 4)
    nvox = int(np.prod(shape))
    labels = np.asarray(resample_from_to(nib.load(mmp), (shape, affine), order=0).dataobj).ravel()
    codes = np.r_[1:181, 201:381]
    pos = np.flatnonzero(np.isin(labels, codes))
    group = np.searchsorted(codes, labels[pos])
    counts = np.bincount(group, minlength=360)
    assert counts.min() > 0
    glasser = csr_matrix((1 / counts[group], (group, pos)), shape=(360, nvox))
    xyz = nib.affines.apply_affine(affine, np.indices(shape).reshape(3, -1).T)
    coords = np.loadtxt(coordinates, delimiter=',', skiprows=1)
    assert np.array_equal(coords[:, 0], np.arange(1, 265))
    spheres = cKDTree(xyz).query_ball_point(coords[:, 1:4], r=5.)
    counts = np.array([len(s) for s in spheres])
    assert counts.min() > 0
    group = np.repeat(np.arange(264), counts)
    power = csr_matrix((1 / counts[group], (group, np.concatenate(spheres))), shape=(264, nvox))
    return glasser, power


def fingerprint_time(ts):
    # Order-independent relative synchrony of the first 48 time points.
    gram = ts.T @ ts
    return normalized(gram[np.triu_indices(48, 1)][None, :])[0]


def examine(job):
    key, fc_paths, ab, mmp, coords = job
    bold = nib.load(ab / 'raw/cpac/filt_global/func_preproc' / (key + '_func_preproc.nii.gz'))
    shape = tuple(bold.shape[:3])
    grid = np.asarray(bold.affine, dtype=np.float64).tobytes()
    matrices = projectors(shape, grid, mmp, coords)
    result = []
    first = np.asarray(bold.dataobj[..., :48], dtype=np.float32).reshape(-1, 48)
    for (folder, suffix), path, projection, n in zip(TS, fc_paths, matrices, SIZES):
        ts = np.load(ab / 'fmri' / folder / (key + suffix))
        assert ts.shape == (n, bold.shape[-1]) and np.isfinite(ts).all()
        fc = np.load(path)
        edges = np.triu_indices(n, 1)
        error = float(np.max(np.abs(fc[edges] - np.corrcoef(ts)[edges])))
        assert error <= 1e-5
        raw = np.arctanh(np.clip(fc.astype(np.float32)[edges], -.999999, .999999))
        native = normalized(ts[:, :48])
        ref = normalized(projection @ first)
        region_r = np.sum(native * ref, axis=1)
        shifted_r = np.sum(native * np.roll(ref, 16, axis=1), axis=1)
        result.append((hashlib.sha256(raw.tobytes()).hexdigest(), error, float(np.median(region_r)),
                       float(np.median(shifted_r)), fingerprint_time(native), fingerprint_time(ref)))
    return bold.shape[-1], tuple(bold.header.get_zooms())[3].item(), bold.header.get_xyzt_units()[1], result


def audit(run, ab, workers):
    people, roster, prior = cohort(run)
    index = run.parent / 'abide_person_inventory_20261111/usable_views.private.csv'
    assert sha(index) == read(prior / 'freeze.json')['view_index']
    with index.open(encoding='utf-8-sig') as handle:
        rows = {(r['SUB_ID'], r['atlas']): r for r in csv.DictReader(handle)}
    with (ab / 'meta/Phenotypic_V1_0b_preprocessed1.csv').open(encoding='utf-8-sig') as handle:
        metadata = {int(r['SUB_ID']): r for r in csv.DictReader(handle)}
    mmp = run.parent / 'atlas_registry_20261110/official/HCP_Tijhuis2022/Glasser/info/MMP_in_MNI_corr.nii.gz'
    coords = run / 'power_2011.csv'
    jobs = []
    for person in people:
        meta = metadata[int(person['id'])]
        assert int(meta['DX_GROUP']) == (1 if person['y'] else 2)
        key = meta['FILE_ID']
        paths = []
        for atlas, suf in zip(ATLASES, ('_glasser.npy', '_power.npy')):
            row = rows[person['id'], atlas]
            path = Path(row['path'])
            assert path.name == key + suf and row['source'] == 'shared' and row['format'] == 'Pearson r'
            paths.append(path)
        jobs.append((key, paths, ab, mmp, coords))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = []
        for i, entry in enumerate(pool.map(examine, jobs, chunksize=4), 1):
            results.append(entry)
            if i % 50 == 0:
                print(f'Checked paired inputs {i}/{len(jobs)}', flush=True)
    frames, trs, units, per_person = zip(*results)
    report = {'n':len(people), 'roster_sha256':roster, 'frames':[min(frames), max(frames)],
              'BOLD_header_TR_counts':dict(Counter(map(str, trs))), 'BOLD_header_time_units':dict(Counter(units)),
              'power_coordinate_sha256':sha(coords), 'MMP_sha256':sha(mmp), 'view_index_sha256':sha(index),
              'matching_FILE_ID_and_frame_counts':len(jobs), 'atlas':{}}
    for j, atlas in enumerate(ATLASES):
        digests, errors, matched_r, shifted_r, native, reference = zip(*(s[j] for s in per_person))
        with np.load(prior / 'stage_probe_436' / (atlas + '.features.private.npz')) as cache:
            assert str(cache['roster_hash']) == roster
            assert [hashlib.sha256(v.tobytes()).hexdigest() for v in cache['raw']] == list(digests)
        similarity = np.stack(native) @ np.stack(reference).T
        matched = np.diag(similarity).copy()
        np.fill_diagonal(similarity, -np.inf)
        best_other = similarity.max(axis=1)
        report['atlas'][atlas] = {'fc_replayed':len(errors), 'cache_rows_exact':len(digests),
            'max_fc_replay_error':max(errors), 'median_ROI_r_vs_same_reference_median_across_people':float(np.median(matched_r)),
            'min_person_median_ROI_r':min(matched_r), 'median_ROI_r_vs_shifted_frames':float(np.median(shifted_r)),
            'time_fingerprint_top1_correct_out_of_436':int((matched > best_other).sum()),
            'matched_fingerprint_r_min_median':[float(matched.min()), float(np.median(matched))],
            'best_other_fingerprint_r_median':float(np.median(best_other))}
    (run / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('abide', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    audit(args.run.resolve(), args.abide, args.workers)
