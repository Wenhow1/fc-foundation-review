"""Summary only: robust row-mean outliers in ABCD and Yale, using stored ROI order."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

N = 268
OFF = ~np.eye(N, dtype=bool)
TRI = np.triu_indices(N, k=1)
NORMAL_MAD = 0.6744897501960817
SEED = 20261201
EXAMPLE = np.random.RandomState(SEED).choice(9092, 3, replace=False)[1]


def assess(matrix):
    assert matrix.shape == (N, N)
    edges = matrix[OFF].reshape(N, N - 1)
    if np.isinf(edges).any():
        raise ValueError("Infinite off-diagonal Pearson correlation")
    nan = np.isnan(edges)
    all_nan = nan.all(axis=1)
    partial = nan.any(axis=1) & ~all_nan
    if partial.any():
        raise ValueError("Partial NaN row: cannot apply the requested 267-edge mean")
    finite_rows = ~all_nan
    means = np.full(N, np.nan)
    means[finite_rows] = edges[finite_rows].mean(axis=1)
    center = np.median(means[finite_rows]) if finite_rows.any() else np.nan
    mad = np.median(np.abs(means[finite_rows] - center)) if finite_rows.any() else np.nan
    if mad == 0:
        raise ValueError("Zero MAD: robust row-mean test undefined")
    rz = NORMAL_MAD * (means - center) / mad
    constant = (edges == edges[:, :1]).all(axis=1)
    zero = (edges == 0).all(axis=1)
    flags = (rz < -3) | constant | zero | all_nan
    return flags, rz, means, constant, zero, all_nan


def write_csv(path, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def abcd_matrices(path):
    with h5py.File(str(path), 'r') as file:
        source = file['fMRI']
        assert source.shape == (9092, N, N)
        for i in range(len(source)):
            yield np.tanh(source[i]).astype(np.float64, copy=False)


def yale_matrices(index):
    rows = [r for r in json.loads((index/'index.private.json').read_text())
            if r['dataset'] == 'YaleNeuroConnect' and 'Shen268' in r['atlases']]
    assert len(rows) == len({r['id'] for r in rows}) == 410
    for row in rows:
        path = index / row['cache']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        with np.load(path, allow_pickle=False) as cache:
            yield cache['fc_Shen268'].astype(np.float64)


def example_stats(matrix, result):
    flags, rz, means, constant, zero, all_nan = result
    global_mean = matrix[TRI].mean()
    z = (matrix - global_mean) / matrix[TRI].std()
    off_z = z[OFF].reshape(N, N - 1)
    blue = (np.median(off_z, axis=1) <= -.5) & ((off_z < 0).mean(axis=1) >= .75)
    records = []
    for i in np.flatnonzero(blue | flags):
        raw = matrix[i, OFF[i]]
        records.append(dict(row=i+1, visual_blue=int(blue[i]), flagged=int(flags[i]),
                            mean_r=means[i], median_r=np.median(raw), min_r=raw.min(),
                            max_r=raw.max(), person_mean_r=global_mean, robust_z=rz[i],
                            constant=int(constant[i]), all_zero=int(zero[i]), n_nan=int(np.isnan(raw).sum())))
    return records


def audit(name, matrices, output):
    person_means, person_flags = [], []
    hits = np.zeros(N, dtype=int)
    hist = np.zeros(N+1, dtype=int)
    conditions = np.zeros(4, dtype=int)
    for i, matrix in enumerate(matrices):
        vals = matrix[TRI]
        assert np.nanmax(np.abs(vals)) <= 1.000001
        result = assess(matrix)
        flags, rz, means, const, zero, missing = result
        person_means.append(means)
        person_flags.append(flags)
        hits += flags
        hist[flags.sum()] += 1
        conditions += [np.count_nonzero(rz < -3),const.sum(),zero.sum(),missing.sum()]
        if name == 'ABCD' and i == EXAMPLE:
            records = example_stats(matrix, result)
            write_csv(output/'abcd_bad_roi_example.csv', records)
    assert hits.sum() == hist @ np.arange(N+1)
    total = int(hist.sum())
    assert total == (9092 if name == 'ABCD' else 410)
    summary = dict(dataset=name,people=total,people_with_flag=total-hist[0],
                   percent_with_flag=100*(total-hist[0])/total,zero_rows_flagged=hist[0],
                   one_row_flagged=hist[1],two_to_five=hist[2:6].sum(),over_five=hist[6:].sum(),
                   flagged_person_rows=hits.sum(),z_below_minus3=conditions[0],constant_rows=conditions[1],
                   all_zero_rows=conditions[2],all_nan_rows=conditions[3],partial_nan_rows=0,zero_mad_people=0)
    means = np.stack(person_means)
    flags = np.stack(person_flags)
    flagged_means = [np.median(col[keep]) if keep.any() else '' for col,keep in zip(means.T,flags.T)]
    return hits, summary, (np.median(means,axis=0), flagged_means)


def run(base, coords, output):
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    summaries = []
    sources = [('ABCD', abcd_matrices(base/'data/ABCD9092.mat')),
               ('Yale', yale_matrices(base/'data/coordinate_v2_task17/revision-6ibr87eg'))]
    ranks, typical = {}, {}
    for name, matrices in sources:
        counts[name], summary, typical[name] = audit(name, matrices, output)
        ranks[name] = np.argsort(np.argsort(-counts[name], kind='stable'), kind='stable') + 1
        summaries.append(summary)
    write_csv(output/'abcd_bad_roi_cohorts.csv', summaries)
    with coords.open() as f:
        template = list(csv.DictReader(f, delimiter='\t'))
    assert [int(row['fc_row']) for row in template] == list(range(1, N+1))
    records = []
    for i, lab in enumerate(template):
        record = dict(row=i+1, reference_lobe=lab['evidence'].split('BioImage Suite lobe ')[-1],
                      x_mm=lab['x_mm'],y_mm=lab['y_mm'],z_mm=lab['z_mm'])
        for name in counts:
            record[name+'_people'] = counts[name][i]
            record[name+'_rank'] = ranks[name][i]
            record[name+'_median_row_mean_all'] = typical[name][0][i]
            record[name+'_median_row_mean_flagged'] = typical[name][1][i]
        records.append(record)
    write_csv(output/'abcd_bad_roi.csv', records)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('coords',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.base,args.coords,args.output)
