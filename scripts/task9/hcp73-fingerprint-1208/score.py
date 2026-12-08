"""Compare full-scan native FC and frozen E20 node features on the Task 16 HCP-A set."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'external16')]
from external16.protocol import digest, identity, read, verified_manifest, write
from frozen_checkpoint import bind, torch
from hcp_coordinate_holdout import FAMILIES, coordinates
from design_rest2_72 import inputs_and_reference

N = 73
MODELS = tuple(f'C3ns-s{seed}-half' for seed in (11, 12, 13, 14))
OUT = Path(__file__).resolve().parent
PANEL = ROOT / 'external16' / 'hcp'
ATLAS_SIZES = tuple(sorted(FAMILIES))
DATA_ROOT = ROOT.parents[1] / 'data'
ROSTER_ROOT = ROOT.parent / 'task6' / 'split-design'


def cohort():
    manifest = verified_manifest(PANEL)
    keys = manifest['people']
    assert len(keys) == len(set(map(identity, keys))) == N
    frozen = read(ROOT / 'external16/cohorts.json')['hcp']
    assert frozen['n'] == N and not any(frozen['overlap'].values())
    import hashlib
    assert frozen['roster_sha256'] == hashlib.sha256('\n'.join(sorted(keys)).encode()).hexdigest()
    first, *_ = inputs_and_reference(archive_root=DATA_ROOT, roster_root=ROSTER_ROOT)
    internal = {identity('HCP-Aging/' + str(p['subject_key'][1])) for p in first}
    assert len(internal) == 72 and not internal.intersection(map(identity, keys))
    return keys, frozen


def unit_centered(values):
    features = np.asarray(values, dtype=np.float64).reshape(-1)
    features -= features.mean()
    scale = np.linalg.norm(features)
    assert np.isfinite(scale) and scale > 0
    return features / scale


def ranks(similarities):
    truth = np.diag(similarities)[:, None]
    rank = 1 + (similarities > truth).sum(axis=1)
    tied = (similarities == truth).sum(axis=1)
    return rank, tied


def bank_features(keys, encoder=None, build=None):
    size = len(keys)
    views = {n: [[], []] for n in ATLAS_SIZES}
    xyz = coordinates(DATA_ROOT / 'gps_stability_20261118') if encoder is not None else None
    triangles = {n: np.triu_indices(n, 1) for n in ATLAS_SIZES}
    with torch.inference_mode():
        for i, key in enumerate(keys):
            with np.load(PANEL / f'hcp-{i:03d}.npz', allow_pickle=False) as bank:
                record = bank['ids'].tolist()
                assert record[0] == 'A02' and key == 'HCP-Aging/' + record[1]
                assert len(set(bank['atlases'].tolist())) == len(ATLAS_SIZES)
                for n in ATLAS_SIZES:
                    for scan in (0, 1):
                        fc = bank[f'{scan}_{n}']
                        assert fc.shape == (n, n) and np.isfinite(fc).all()
                        if encoder is None:
                            vector = fc[triangles[n]]
                        else:
                            matrix = torch.from_numpy(fc)
                            mask = torch.zeros_like(matrix, dtype=torch.bool)
                            graph = build('HCP-Aging/' + FAMILIES[n], matrix, xyz['A02', n]['true'], mask, None, False)
                            vector = encoder.encode([graph])[0].numpy()
                            assert vector.shape == (n, 1024)
                        views[n][scan].append(unit_centered(vector))
    all_ranks = []
    all_tied = []
    for a, b in views.values():
        sim = np.stack(a) @ np.stack(b).T
        assert sim.shape == (size, size) and np.isfinite(sim).all()
        forward, forward_tied = ranks(sim)
        reverse, reverse_tied = ranks(sim.T)
        all_ranks.append([forward, reverse])
        all_tied.append([forward_tied, reverse_tied])
    return np.asarray(all_ranks), np.asarray(all_tied)


def measure(rank, tied):
    hits = (rank == 1) / tied
    return hits


def by_atlas(hits):
    return {
        FAMILIES[n]: {
            'forward_pct': float(100 * hits[i, 0].mean()),
            'reverse_pct': float(100 * hits[i, 1].mean()),
            'both_pct': float(100 * hits[i].mean()),
        }
        for i, n in enumerate(ATLAS_SIZES)
    }


def score_one(tag, keys, smoke=False):
    if tag == 'raw':
        checkpoint = None
        rank, tied = bank_features(keys)
    else:
        encoder, build, archive, checkpoint, _ = bind(tag)
        assert archive['epoch'] == 20 and archive['config']['seed'] == int(tag.split('-')[1][1:])
        rank, tied = bank_features(keys, encoder, build)
    if not smoke:
        dest = OUT / (tag + '.private.npz')
        tmp = dest.with_suffix('.next.npz')
        np.savez(tmp, keys=np.asarray(keys), rank=rank, tied=tied,
                 checkpoint_sha256=digest(checkpoint) if checkpoint else '')
        tmp.replace(dest)
    return {'n': len(keys), 'by_atlas': by_atlas(measure(rank, tied))}


def summarized(hits):
    return {
        'by_atlas': by_atlas(hits),
        'forward_pct': float(100 * hits[:, 0].mean()),
        'reverse_pct': float(100 * hits[:, 1].mean()),
        'both_pct': float(100 * hits.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    keys, receipt = cohort()
    if args.smoke:
        for tag in ('raw', MODELS[0]):
            print(tag, score_one(tag, keys[:2], smoke=True), flush=True)
        return
    sha = digest(Path(__file__))
    hits, checkpoints = {}, {}
    for tag in ('raw', *MODELS):
        cache = OUT / (tag + '.private.npz')
        if not cache.exists():
            write(OUT / 'status.json', {'state': 'running', 'method': tag})
            score_one(tag, keys)
        with np.load(cache, allow_pickle=False) as row:
            assert row['keys'].tolist() == keys and row['rank'].shape == (len(ATLAS_SIZES), 2, N)
            hits[tag] = measure(row['rank'], row['tied'])
            checkpoints[tag] = str(row['checkpoint_sha256'])
    model_hits = np.mean([hits[tag] for tag in MODELS], axis=0)
    delta_by_person = (model_hits - hits['raw']).mean(axis=(0, 1))
    draws = np.random.default_rng(11).integers(N, size=(2000, N))
    group = summarized(model_hits)
    group['seed_sd_both_pct'] = float(np.std([100 * hits[tag].mean() for tag in MODELS], ddof=1))
    result = {
        'n': N, 'chance_pct': 100 / N, 'atlases': [FAMILIES[n] for n in ATLAS_SIZES],
        'script_sha256': sha, 'manifest_sha256': digest(PANEL / 'manifest.private.json'),
        'roster_sha256': receipt['roster_sha256'], 'overlap': receipt['overlap'],
        'overlap_internal_72': 0, 'checkpoint_sha256': checkpoints,
        'methods': {tag: summarized(score) for tag, score in hits.items()},
        'C3ns-half': group,
        'delta_both_pp': float(100 * delta_by_person.mean()),
        'delta_fixed_gallery_ci95_pp': (100 * np.quantile(delta_by_person[draws].mean(1), (.025, .975))).tolist(),
    }
    write(OUT / 'summary.json', result)
    write(OUT / 'status.json', {'state': 'complete', 'n': N})


if __name__ == '__main__':
    main()
