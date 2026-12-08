"""Compare three fixed readouts of an existing ABIDE Glasser node cache."""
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


def readouts(nodes, table):
    with table.open() as handle:
        rows = sorted(csv.DictReader(handle, delimiter='\t'), key=lambda row: int(row['ABIDE_row_1based']))
    np.testing.assert_array_equal([int(r['ABIDE_row_1based']) for r in rows], np.arange(1, 361))
    groups = np.array([int(r['network_1based']) for r in rows]) - 1
    np.testing.assert_array_equal(np.unique(groups), np.arange(12))
    counts = np.bincount(groups)
    weights = np.eye(12)[groups] / counts
    np.testing.assert_allclose(weights.sum(axis=0), 1)
    pooled = weights.T @ nodes
    reference = np.stack([nodes[:, groups == g].mean(axis=1) for g in range(12)], axis=1)
    np.testing.assert_allclose(pooled, reference, rtol=0, atol=1e-12)
    global_mean = nodes.mean(axis=1)
    np.testing.assert_allclose((pooled * counts[None, :, None]).sum(axis=1) / 360,
                               global_mean, rtol=0, atol=1e-12)
    return {'network': pooled.reshape(len(nodes), 384), 'global': global_mean}, counts


def run(out, verify):
    pair = out.parent / 'abide_encoded_pair_436_20261112'
    raw = out.parent / 'abide_raw_glasser_power_436_20261112'
    trajectory = out.parent / 'glasser_matched_epoch10_20261112'
    protocol = read(out / 'protocol.json')
    assert sha(pair / 'result.json') == protocol['source_result_sha256']
    prior = read(pair / 'result.json')
    assert sha(pair / 'protocol.json') == prior['protocol_sha256']
    cfg = read(pair / 'protocol.json')
    assert sha(raw / 'protocol.json') == cfg['raw_protocol_sha256']
    fit_cfg = read(raw / 'protocol.json')
    assert sha(Path(one_fold.__code__.co_filename)) == cfg['raw_fit_script_sha256']
    rows, roster, _ = cohort(pair)
    assert roster == prior['roster_sha256']
    y = np.array([r['y'] for r in rows])
    folds = np.array([r['fold'] for r in rows])
    with np.load(pair / 'predictions.private.npz') as archive:
        np.testing.assert_array_equal(archive['y'], y)
        np.testing.assert_array_equal(archive['fold'], folds)
        assert str(archive['roster_hash']) == roster
        scores = {'flat': archive['Glasser']}
    assert outcome(scores['flat'], y, folds) == prior['metrics']['Glasser']
    node_cache = np.load(trajectory / 'probe_010/ABIDE.features.private.npy', mmap_mode='r')
    assert node_cache.shape == (436, 360 * 32)
    digest = hashlib.sha256(node_cache.tobytes()).hexdigest()
    assert digest == prior['feature_sha256']['Glasser360']
    table = trajectory / 'configs/glasser_cabnp/cortical_rows.tsv'
    assert sha(table) == cfg['mapping_sha256']
    features, counts = readouts(node_cache.astype(np.float64).reshape(436, 360, 32), table)
    settings = {}
    for name, x in features.items():
        scores[name] = np.full(len(y), np.nan)
        settings[name] = []
        for k in range(5):
            train, test = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            split = StratifiedKFold(5, shuffle=True, random_state=20261112 + k)
            inner = list(split.split(train, y[train]))
            logits, _, details = one_fold(x, y[train], train, test, inner, fit_cfg['C_grid'])
            scores[name][test] = expit(logits)
            settings[name].append(details)
        assert np.isfinite(scores[name]).all()
    metrics = {name: outcome(p, y, folds) for name, p in scores.items()}
    deltas = {}
    for name in ('flat', 'global'):
        interval = paired_interval(y, folds, scores['network'][None], scores[name][None], fit_cfg)
        diffs = np.subtract(metrics['network']['AUROC_per_fold'], metrics[name]['AUROC_per_fold'])
        deltas[name] = {'network_minus_comparator': float(diffs.mean()), 'paired_95CI': interval,
                        'per_fold': diffs.tolist()}
    result = {'metrics': metrics, 'comparisons': deltas, 'n': len(y), 'ASD': int(y.sum()),
              'network_sizes': counts.tolist(), 'fold_settings': settings, 'bootstrap_draws': fit_cfg['bootstrap_draws'],
              'source_result_sha256': protocol['source_result_sha256'], 'node_cache_sha256': digest,
              'roster_sha256': roster, 'mapping_sha256': sha(table), 'script_sha256': sha(Path(__file__)),
              'protocol_sha256': sha(out / 'protocol.json')}
    if verify:
        assert result == read(out / 'result.json')
        with np.load(out / 'predictions.private.npz') as saved:
            for name, p in scores.items():
                np.testing.assert_array_equal(p, saved[name])
        print('Independent refit reproduced all probabilities and comparisons.')
    else:
        (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        np.savez(out / 'predictions.private.npz', **scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.directory.resolve(), args.verify)
