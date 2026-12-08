"""Export private frozen features with the original native rule-b inputs and roster."""
import fcntl
import os
from pathlib import Path
import sys

import numpy as np
import torch

D = Path(__file__).resolve().parent
ROOT = D / 'head1207'
TAG = 'C3ns-s11-half'
TASKS = {'asd': 757, 'adhd': 277, 'ucla': 171}
BASE = D.parent / 'task7-stable/train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1'
sys.path.insert(0, str(D.parent / 'task7-j'))
from native import f, h, legacy
from frozen_checkpoint import bind


def extract():
    torch.set_num_threads(2)
    model, build, checkpoint, path, _ = bind(TAG)
    receipt = h.read(D / 'eval' / TAG / 'complete.json')
    assert checkpoint['epoch'] == 20 and checkpoint['config']['seed'] == 11
    assert checkpoint['config']['arm'] == 'noSim' and len(model.layers) == 1
    assert f.digest(path) == receipt['sha']
    for task, n in TASKS.items():
        folder = ROOT / 'private' / task
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / 'ready.json').exists():
            assert h.read(folder / 'ready.json')['checkpoint'] == receipt['sha']
            continue
        ref_path = D / 'eval' / TAG / (task + '.private.json')
        ref = h.read(ref_path)
        old = h.read(D.parent / 'task7-l' / (task + '.private.json'))
        assert len(set(ref['keys'])) == n and set(ref['fold']) == set(range(5))
        assert all(ref[key] == old[key] for key in ('keys', 'fold', 'y')) and ref['site'] == old['sites']
        _, rows = h.roster(BASE / 'development', task, False)
        source, _ = f.approved_rows(BASE / 'development', task)
        lookup = {r['key']: (r, s) for r, s in zip(rows, source)}
        keys = ref['keys']
        if task == 'adhd':
            assert set(ref['site']) == {'PKU', 'KKI'}
        atlases = ('CC200', 'AAL116') if task == 'asd' else ('Power264',)
        views = {}
        for atlas in atlases:
            indices = np.flatnonzero([atlas in lookup[key][0]['atlases'] for key in keys])
            width = {'CC200': 200, 'AAL116': 116, 'Power264': 264}[atlas]
            final = folder / (atlas + '.npy')
            if not final.exists():
                temporary = final.with_suffix('.partial')
                features = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32,
                                                     shape=(len(indices), width, 1024))
                seen = set()
                with torch.inference_mode():
                    for j, index in enumerate(indices):
                        _, row = lookup[keys[index]]
                        name, fc, xyz = next(iter(legacy.e.w.views(
                            dict(row, atlases=[atlas]), legacy.e.DATA, seen)))
                        assert name == atlas and len(fc) == width
                        view = build(row['dataset']+'/'+atlas, fc, xyz,
                                     torch.zeros_like(fc, dtype=torch.bool), None, False)
                        z = model.encode([view])[0].numpy()
                        assert z.shape == (width, 1024) and np.isfinite(z).all()
                        features[j] = z
                        if j == 0 or (j+1) % 50 == 0:
                            h.write(ROOT / 'features.json',
                                    dict(task=task, atlas=atlas, done=j+1, total=len(indices)))
                features.flush()
                del features
                temporary.replace(final)
            views[atlas] = indices.tolist()
        assert set.union(*(set(v) for v in views.values())) == set(range(n))
        # Keep insertion order of atlas priority in a separate array.
        h.write(folder / 'ready.json', dict(checkpoint=receipt['sha'],
                prediction_sha=f.digest(ref_path), atlas_order=list(atlases), views=views,
                **{key: ref[key] for key in ('keys', 'y', 'fold', 'site')}))
        print(task, n, {a: len(ix) for a, ix in views.items()}, flush=True)
    h.write(ROOT / 'features.json', dict(stage='ready'))


if __name__ == '__main__':
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True)
    with (ROOT / 'features.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        extract()
