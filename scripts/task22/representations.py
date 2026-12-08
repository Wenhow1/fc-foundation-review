"""Task 22 §7: split the actual GPS input and output, then replay rule-b H1."""
import fcntl
import inspect
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0, str(Q))

import numpy as np
from common116 import atlas_fc, cohorts, mapping, native_lr, paired_draws, task_metrics, torch
from external16.protocol import digest, read, write
from frozen_checkpoint import bind
from head1207_common import SOURCE, inputs
from task22.registry import MODEL, OUT
from train14 import single_layer

TASKS = ('asd', 'adhd', 'ucla')
KINDS = ('H0', 'output-H0', 'output')
MODELS = (MODEL, 'random')
PRIVATE = D/'private'/'representations'


def source():
    dev, _, index, _ = cohorts()
    return {t: {row['key']: row for row in rows} for t, rows in dev.items()}, index


def fit(matrices, roster, ref):
    y, site, fold, keys = (np.asarray(ref[k]) for k in ('y', 'site', 'fold', 'keys'))
    p = np.full(len(y), np.nan)
    for atlas in roster['atlas_order']:
        available = np.isin(np.arange(len(y)), roster['views'][atlas])
        pred, _, _ = native_lr(matrices[atlas], y, site, fold, keys, keys, available)
        take = ~np.isfinite(p) & np.isfinite(pred)
        p[take] = pred[take]
    assert np.isfinite(p).all()
    return p


def gps_lines(layer):
    lines, first = inspect.getsourcelines(type(layer).forward)
    residual = [first+i for i, line in enumerate(lines)
                if any(term in line.replace(' ', '') for term in ('h+x', 'x+h', 'out+self.mlp'))]
    assert residual, (type(layer), first)
    return dict(file=Path(inspect.getsourcefile(type(layer))).name, lines=residual)


@torch.inference_mode()
def atlas_kernels(task, atlas, members, roster, rows, index, model, random, build):
    n = len(roster['keys'])
    buffers = {t: {kind: np.empty((len(members), 116*1024)) for kind in KINDS}
               for t in MODELS}
    cache = np.load(SOURCE/f'dev-{task}-{atlas}.npy', mmap_mode='r', allow_pickle=False)
    raw = None
    seen = set()
    captured = []
    def save_input(_layer, args):
        captured.append(args[0].detach().clone())

    hooks = [encoder.layers[0].register_forward_pre_hook(save_input) for encoder in (model, random)]
    mismatch = 0.
    try:
        for i, member in enumerate(members):
            key = roster['keys'][member]
            cell, fc, coords = atlas_fc(rows[key], atlas, index, seen, None)
            w, _ = mapping(cell)
            graph = build(cell, fc, coords, torch.zeros_like(fc, dtype=torch.bool), None, False)
            if raw is None:
                tri = np.triu_indices(len(fc), 1)
                raw = np.empty((len(members), len(tri[0])))
            raw[i] = fc.numpy()[tri]
            for tag, encoder in zip(MODELS, (model, random), strict=True):
                captured.clear()
                output = encoder.encode([graph])[0].numpy()
                assert len(captured) == 1 and captured[0].shape == output.shape
                h0 = w@captured[0].numpy()
                full = w@output
                increment = full-h0
                np.testing.assert_allclose(h0+increment, full, atol=1e-12, rtol=0)
                if tag == MODEL:
                    mismatch = max(mismatch, float(np.max(np.abs(full-cache[i]))))
                    np.testing.assert_allclose(full, cache[i], atol=1e-8, rtol=0)
                for kind, value in zip(KINDS, (h0, increment, full), strict=True):
                    assert np.isfinite(value).all()
                    buffers[tag][kind][i] = value.ravel()
            if (i+1)%50 == 0 or i+1 == len(members):
                write(OUT/'split-progress.json', dict(state='encoding', task=task, atlas=atlas,
                                                      done=i+1, total=len(members)))
    finally:
        for handle in hooks:
            handle.remove()

    def gram(x):
        out = np.zeros((n, n))
        out[np.ix_(members, members)] = x@x.T
        return out

    blocks = {f'{tag}/{kind}': gram(buffers[tag].pop(kind)) for tag in MODELS for kind in KINDS}
    return blocks | {'pearson': gram(raw)}, mismatch


def run():
    dev, index = source()
    model, build, _, checkpoint, _ = bind(MODEL)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        random = single_layer()
    random.eval().requires_grad_(False)
    assert list(model.state_dict()) == list(random.state_dict())
    assert all(x.shape == y.shape for x, y in zip(model.state_dict().values(), random.state_dict().values(), strict=True))
    sha = digest(checkpoint)
    evidence = gps_lines(model.layers[0])
    for task in TASKS:
        output = OUT/f'{task}-split.json'
        if output.is_file():
            assert read(output)['checkpoint'] == sha
            continue
        _, roster, ref, accepted = inputs(task)
        assert roster['checkpoint'] == sha
        packs = {}
        mismatch = {}
        for atlas in roster['atlas_order']:
            path = PRIVATE/f'{task}-{atlas}.npz'
            checked = PRIVATE/f'{task}-{atlas}.json'
            if not (path.is_file() and checked.is_file()):
                ix = np.asarray(roster['views'][atlas])
                blocks, difference = atlas_kernels(task, atlas, ix, roster, dev[task], index, model, random, build)
                temp = path.with_suffix('.partial')
                with temp.open('wb') as handle:
                    np.savez(handle, **blocks)
                temp.replace(path)
                write(checked, dict(checkpoint=sha, mismatch=difference))
            cache = read(checked)
            assert cache['checkpoint'] == sha
            mismatch[atlas] = cache['mismatch']
            with np.load(path, allow_pickle=False) as payload:
                packs[atlas] = dict(payload)
        write(OUT/'split-progress.json', dict(state='fitting', task=task))
        predictions = {}
        summary = []
        for tag in MODELS:
            for kind in KINDS:
                key = f'{tag}/{kind}'
                predictions[key] = fit({a: b[key] for a, b in packs.items()}, roster, ref)
            full = predictions[f'{tag}/output']
            if tag == MODEL:
                np.testing.assert_allclose(full, ref['p'], atol=1e-8, rtol=0)
                np.testing.assert_allclose(task_metrics(ref, full),
                                           accepted['output']['dev']['b']['metrics'], atol=1e-12, rtol=0)
            for kind in KINDS:
                p = predictions[f'{tag}/{kind}']
                score = task_metrics(ref, p)
                draws = paired_draws(dict(ref, p=p), dict(ref, p=full))
                summary.append(dict(model=tag, representation=kind, metrics=score.tolist(),
                                    delta_auc=float(score[0]-task_metrics(ref, full)[0]),
                                    ci95=np.quantile(draws[:, 0], (.025, .975)).tolist()))
        write(PRIVATE/f'{task}-oof.json', dict({k:ref[k] for k in ('keys','y','site','fold')},
                                              p={k:v.tolist() for k,v in predictions.items()}))
        write(output, dict(state='complete', n=len(ref['keys']), checkpoint=sha, init_seed=11,
                           full_replay=float(np.max(np.abs(predictions[f'{MODEL}/output']-ref['p']))),
                           bank_replay=mismatch, gps=evidence, scores=summary))
    write(OUT/'split-progress.json', dict(state='complete'))


if __name__ == '__main__':
    os.umask(0o077)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (D/'split.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(OUT/'split-progress.json', dict(state='binding'))
        try:
            run()
        except Exception as exc:
            write(OUT/'split-progress.json', dict(state='failed', reason=type(exc).__name__))
            raise
