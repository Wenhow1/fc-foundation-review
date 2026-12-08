"""CPU replay. Run in the private task16 server directory; publish only aggregate JSON."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path('/data2/project-user/neurostorm_2d/fc_foundation')
RELEASE = Path('/data/data_repo/FC_dataset/individual_standard')


def score(ts, saved):
    n = len(saved)
    assert ts.ndim == 2 and ts.shape[1] == n and np.isfinite(ts).all()
    actual = np.corrcoef(ts.T)
    idx = np.triu_indices(n, 1)
    x, y = actual[idx], saved[idx]
    assert np.isfinite(y).all()
    # Constant time series cannot verify those rows. Record incomplete cases explicitly.
    valid = np.isfinite(x)
    row_r = []
    for i in range(n):
        keep = np.isfinite(actual[i]) & (np.arange(n) != i)
        if keep.sum() >= 2 and np.ptp(actual[i, keep]) and np.ptp(saved[i, keep]):
            row_r.append(np.corrcoef(actual[i, keep], saved[i, keep])[0, 1])
    return dict(edge_r=float(np.corrcoef(x[valid], y[valid])[0, 1]), row_median=float(np.median(row_r)),
                max_abs=float(np.max(np.abs(x[valid] - y[valid]))), unverified_edges=int((~valid).sum()),
                verified_rows=len(row_r), frames=len(ts))


def candidate_ids(dataset, column):
    with (RELEASE / dataset / 'source/participants.tsv').open() as f:
        return {r[column] for r in csv.DictReader(f, delimiter='\t')}


def audit(n):
    people = defaultdict(list)
    if n in (268, 368):
        approved = candidate_ids('A09', 'participant_id')
        root = RELEASE / f'A09/source/derivatives/MC_Shen{n}'
        for fc in sorted(root.glob(f'sub-*/ses-01/func/*_task-rest_run-*_atlas-shen{n}_desc-bis_matrix.tsv')):
            person = fc.name.split('_')[0]
            assert person in approved and fc.parents[2].name == person
            ts = Path('private') / fc.name.replace('_matrix.tsv', '_timeseries.tsv')
            people[person].append((fc, ts))
        ids = sorted(people)
        selected = {ids[i * (len(ids)-1) // 23] for i in range(24)}
    else:
        assert n == 391
        approved = candidate_ids('A07', 'ID')
        root, = (PROJECT/'intake_20261110/extracted/A07').glob('*/data/iPA_391')
        for fc in sorted((root/'fc').glob('fc_sub-*.csv')):
            person = fc.stem.removeprefix('fc_')
            assert person in approved
            people[person].append((fc, root/'ts'/f'ts_{person}_391.txt'))
        selected = set(people)
    assert set(people) == approved
    stats, all_checks, clean, skips = [], [], [], Counter()
    accepted_runs = 0
    out = Path('private') / f'person_views_{n}'
    out.mkdir(exist_ok=True)
    for person, runs in sorted(people.items()):
        accepted, checks = [], []
        for fc, ts in runs:
            if fc.stat().st_size == 0:
                receipt = json.loads(Path(str(fc) + ".receipt.json").read_text())
                assert receipt["size"] == 0 and receipt["sha256"] == hashlib.sha256(b"").hexdigest()
                skips["empty_source_runs"] += 1
                continue
            original = np.loadtxt(fc)
            assert original.shape == (n, n)
            r = np.tanh(original) if n != 391 else original.copy()
            off = ~np.eye(n, dtype=bool)
            if not np.isfinite(r[off]).all() or not np.allclose(r[off], r.T[off], atol=1.e-6, rtol=0):
                raise ValueError(f'Invalid FC: {fc}')
            assert np.max(np.abs(r[off])) <= 1
            np.fill_diagonal(r, 1.)
            # Zero-profile rows can denote a missing ROI; do not silently average them.
            empty = np.all((r == 0) | ~off, axis=1)
            if person in selected:
                if n == 391:
                    signals = np.loadtxt(ts)
                else:
                    with ts.open() as f:
                        header = f.readline().strip().split('\t')
                    assert [h.strip() for h in header] == ['ROI'] + [f'ROI {i}' for i in range(n)]
                    raw = np.loadtxt(ts, skiprows=1)
                    assert np.array_equal(raw[:, 0], np.arange(len(raw)))
                    signals = raw[:, 1:]
                result = score(signals, r)
                result.update(person=person, run=fc.name, sha_ts=hashlib.sha256(ts.read_bytes()).hexdigest(),
                              sha_fc=hashlib.sha256(fc.read_bytes()).hexdigest())
                checks.append(result)
                all_checks.append(result)
            if empty.any():
                skips['zero_profile_runs'] += 1
                continue
            accepted.append(r)
            accepted_runs += 1
        if accepted:
            np.save(out/f'{person}.npy', np.mean(accepted, axis=0).astype('float32'), allow_pickle=False)
            clean.append(person)
        if checks:
            stats.append((np.median([x['edge_r'] for x in checks]), np.median([x['row_median'] for x in checks])))
    Path(f'private/replay_{n}.json').write_text(json.dumps(all_checks, indent=2))
    summary = dict(rois=n, people=len(people), runs=sum(map(len, people.values())),
                   run_hist=dict(sorted(Counter(map(len, people.values())).items())), usable_people=len(clean),
                   usable_runs=accepted_runs, skipped=dict(skips), replay_people=len(stats), replay_runs=len(all_checks),
                   unique_edges=n*(n-1)//2, person_median_edge_r_min=np.min(stats, axis=0)[0],
                   person_median_edge_r_median=np.median(stats, axis=0)[0], person_median_row_r_min=np.min(stats,axis=0)[1],
                   min_run_edge_r=min(x['edge_r'] for x in all_checks), max_edge_error=max(x['max_abs'] for x in all_checks),
                   incomplete_replays=sum(x['unverified_edges']>0 for x in all_checks),
                   max_unverified_edges=max(x['unverified_edges'] for x in all_checks),
                   min_verified_rows=min(x['verified_rows'] for x in all_checks),
                   min_frames=min(x['frames'] for x in all_checks), max_frames=max(x['frames'] for x in all_checks))
    assert np.isfinite(stats).all()
    Path(f'results/replay_{n}.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('n', type=int, choices=(268,368,391))
    audit(parser.parse_args().n)
