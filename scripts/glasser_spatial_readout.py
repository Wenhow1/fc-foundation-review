"""Evaluate fixed atlas-only spatial readouts with the original 436-person protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from audit_abide_raw_pair import cohort, read, sha
from classify_abide_people5 import paired_interval
from run_abide_encoded_pair import outcome
from run_abide_raw_pair import one_fold


def evaluate(out, verify):
    protocol = read(out / 'protocol.json')
    old = out.parent / 'glasser_network_readout_436_20261112'
    pair = out.parent / 'abide_encoded_pair_436_20261112'
    raw = out.parent / 'abide_raw_glasser_power_436_20261112'
    traj = out.parent / 'glasser_matched_epoch10_20261112'
    assert sha(old / 'result.json') == protocol['source_result_sha256']
    baseline = read(old / 'result.json')
    assert sha(pair / 'result.json') == baseline['source_result_sha256']
    assert sha(pair / 'protocol.json') == read(pair / 'result.json')['protocol_sha256']
    cfg = read(pair / 'protocol.json')
    assert sha(raw / 'protocol.json') == cfg['raw_protocol_sha256']
    assert sha(Path(one_fold.__code__.co_filename)) == cfg['raw_fit_script_sha256']
    fit_cfg = read(raw / 'protocol.json')
    rows, roster, _ = cohort(pair)
    assert roster == baseline['roster_sha256']
    y = np.array([r['y'] for r in rows])
    folds = np.array([r['fold'] for r in rows])
    with np.load(old / 'predictions.private.npz') as cache:
        scores = {k: cache[n] for k, n in [(1, 'global'), (12, 'network'), (360, 'flat')]}
    with np.load(pair / 'predictions.private.npz') as archive:
        np.testing.assert_array_equal(archive['y'], y)
        np.testing.assert_array_equal(archive['fold'], folds)
        np.testing.assert_array_equal(scores[360], archive['Glasser'])
    for k, n in [(1, 'global'), (12, 'network'), (360, 'flat')]:
        assert outcome(scores[k], y, folds) == baseline['metrics'][n]
    cache = np.load(traj / 'probe_010/ABIDE.features.private.npy', mmap_mode='r')
    assert hashlib.sha256(cache.tobytes()).hexdigest() == baseline['node_cache_sha256']
    nodes = cache.reshape(436, 360, 32).astype(np.float64)
    assert sha(out / 'blocks.tsv') == protocol['blocks_sha256']
    with (out / 'blocks.tsv').open() as handle:
        blocks = list(csv.DictReader(handle, delimiter='\t'))
    np.testing.assert_array_equal([int(r['ABIDE_row']) for r in blocks], np.arange(1, 361))
    settings, sizes = {}, {}
    for k in (24, 48, 96):
        groups = np.array([int(r[f'K{k}']) - 1 for r in blocks])
        np.testing.assert_array_equal(np.unique(groups), np.arange(k))
        counts = np.bincount(groups)
        sizes[k] = counts.tolist()
        pooled = np.stack([nodes[:, groups == j].mean(axis=1) for j in range(k)], axis=1)
        weights = np.eye(k)[groups] / counts
        np.testing.assert_allclose(weights.T @ nodes, pooled, rtol=0, atol=1e-12)
        features = pooled.reshape(len(y), k * 32)
        scores[k] = np.full(len(y), np.nan)
        settings[k] = []
        for f in range(5):
            tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            inner = list(StratifiedKFold(5, shuffle=True, random_state=20261112+f).split(tr, y[tr]))
            logits, _, fit = one_fold(features, y[tr], tr, te, inner, fit_cfg['C_grid'])
            scores[k][te] = expit(logits)
            settings[k].append(fit)
        assert np.isfinite(scores[k]).all()
    metrics = {}
    for k in sorted(scores):
        m = outcome(scores[k], y, folds)
        m['delta_to_flat'] = m['AUROC'] - baseline['metrics']['flat']['AUROC']
        m['paired_95CI'] = paired_interval(y, folds, scores[k][None], scores[360][None], fit_cfg)
        metrics[str(k)] = m
    assert metrics['12']['paired_95CI'] == baseline['comparisons']['flat']['paired_95CI']
    assert metrics['360']['paired_95CI'] == [0., 0.]
    result = {'metrics': metrics, 'block_sizes': sizes, 'settings': settings, 'n': len(y), 'ASD': int(y.sum()),
              'protocol_sha256': sha(out/'protocol.json'), 'blocks_sha256': protocol['blocks_sha256'],
              'node_cache_sha256': baseline['node_cache_sha256'], 'roster_sha256': roster,
              'script_sha256': sha(Path(__file__)), 'bootstrap_draws': fit_cfg['bootstrap_draws']}
    # Normalize integer dictionary keys for the JSON round trip.
    result = json.loads(json.dumps(result, allow_nan=False))
    if verify:
        assert result == read(out / 'result.json')
        with np.load(out / 'predictions.private.npz') as saved:
            for k, p in scores.items():
                np.testing.assert_array_equal(p, saved[str(k)])
        print('Independent refit reproduced every OOF probability and paired interval.')
    else:
        (out/'result.json').write_text(json.dumps(result, indent=2) + '\n')
        np.savez(out/'predictions.private.npz', **{str(k): p for k, p in scores.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    evaluate(a.directory.resolve(), a.verify)
