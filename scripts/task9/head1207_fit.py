"""Train the nested CPU MLP, keeping the registered development split and rule b."""
import fcntl
import os
from pathlib import Path
import resource
from statistics import median
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from head1207_features import D, ROOT, TAG, TASKS, f, h
from native import auc
from seed12_metrics import paired_metrics, task_metrics

DROPOUT = (.2, .5)
EPOCHS, PATIENCE, BATCH, THREADS = 40, 8, 64, 4
LR, WEIGHT_DECAY = .001, .01
FIT_ROOT = ROOT / 'private/fits'


def state(phase, **detail):
    h.write(ROOT / 'status.json', dict(state=phase, time=time.time(), **detail))


def save_checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.next')
    torch.save(value, temporary)
    temporary.replace(path)


def fit(x, y, sites, train, valid, drop, seed, prefix, epochs=EPOCHS, inner=True,
        factory=None, checkpoints=False, stop_after=None, lr=LR, weight_decay=WEIGHT_DECAY):
    curve = prefix / 'curve.json' if prefix else None
    receipt = prefix / 'done.private.json' if prefix else None
    last = prefix / 'last.pt' if checkpoints else None
    if receipt and receipt.exists():
        return h.read(receipt)
    torch.manual_seed(seed)
    model = (factory(drop) if factory else
             nn.Sequential(nn.Linear(x.shape[1], 64), nn.LayerNorm(64), nn.ReLU(),
                           nn.Dropout(drop), nn.Linear(64, 1)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    labels = torch.as_tensor(y, dtype=torch.float32)
    train_weights = class_weights(y[train])
    history, predictions = [], None
    best_epoch, best_loss = 0, float('inf')

    @torch.inference_mode()
    def score(indices):
        model.eval()
        z = torch.cat([model(torch.from_numpy(x[ix])).flatten()
                       for ix in np.array_split(indices, (len(indices)+BATCH-1)//BATCH)])
        target = labels[indices]
        raw = F.binary_cross_entropy_with_logits(z, target, reduction='none')
        p = z.sigmoid().numpy()
        loss = float((raw * class_weights(y[indices])[y[indices]]).mean())
        return dict(n=len(indices), loss=loss, log_loss=float(raw.mean()),
                    auc=float(auc(y[indices], p, sites[indices]))), p

    rng = np.random.default_rng(seed)
    if last and last.is_file():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        assert saved['epochs'] == epochs and saved['inner'] == inner and saved['seed'] == seed
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        rng.bit_generator.state = saved['numpy_rng']
        history, predictions = saved['history'], saved['predictions']
        best_epoch, best_loss = saved['best_epoch'], saved['best_loss']
    for epoch in range(len(history)+1, epochs+1):
        if inner and len(history) - best_epoch >= PATIENCE:
            break
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), BATCH):
            ix = order[start:start+BATCH]
            opt.zero_grad(set_to_none=True)
            z = model(torch.from_numpy(x[ix])).flatten()
            raw = F.binary_cross_entropy_with_logits(z, labels[ix], reduction='none')
            loss = (raw * train_weights[y[ix]]).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite supervised training loss')
            loss.backward()
            opt.step()
        row = dict(epoch=epoch, train=score(train)[0])
        if inner:
            row['validation'], probability = score(valid)
            if row['validation']['loss'] < best_loss:
                best_epoch, best_loss, predictions = epoch, row['validation']['loss'], probability
        history.append(row)
        if curve:
            h.write(curve, history)
        if last:
            model_state = model.state_dict()
            weights = dict(model=model_state, epoch=epoch, seed=seed)
            if inner and best_epoch == epoch:
                save_checkpoint(prefix/'best.pt', weights)
            if epoch % 5 == 0 or epoch == epochs or (inner and epoch-best_epoch >= PATIENCE):
                save_checkpoint(prefix/f'epoch_{epoch:03}.pt', weights)
            save_checkpoint(last, dict(
                model=model_state, optimizer=opt.state_dict(), epochs=epochs, inner=inner, seed=seed,
                torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                history=history, predictions=predictions, best_epoch=best_epoch, best_loss=best_loss))
        if stop_after == epoch:
            return None
    if inner:
        result = dict(best_epoch=best_epoch, val_loss=best_loss, predictions=predictions.tolist())
    else:
        outer, predictions = score(valid)
        result = dict(best_epoch=epochs, outer_evaluation=outer, predictions=predictions.tolist())
    if receipt:
        h.write(receipt, result)
    return result


def class_weights(y):
    counts = np.bincount(y, minlength=2)
    assert np.all(counts)
    return torch.as_tensor(len(y) / (2*counts), dtype=torch.float32)


def project(bank, train, valid):
    """Re-fit an independent PCA only on the fitting people of this split."""
    rows = np.r_[train, valid]
    rank = min(64, len(train)-1)
    out = np.zeros((len(rows), bank.shape[1], 64), dtype=np.float32)
    for region in range(bank.shape[1]):
        model = PCA(n_components=rank, svd_solver='randomized', random_state=11)
        model.fit(bank[train, region, :])
        out[:, region, :rank] = model.transform(bank[rows, region, :])
    assert np.isfinite(out).all()
    return out.reshape(len(rows), -1), np.arange(len(train)), np.arange(len(train), len(rows))


def split_features(bank, train, valid, compressed):
    if compressed:
        x, a, b = project(bank, train, valid)
        return x, a, b, np.r_[train, valid]
    return bank.reshape(len(bank), -1), train, valid, np.arange(len(bank))


def lr_scores(x, y, a, b, grid, file):
    if file.is_file():
        return h.read(file)
    indices = np.arange(len(x))
    train, valid, _, _ = h.coordinates(x, indices, np.ones(len(x)), a, b)
    result = {}
    for c in grid:
        model = LogisticRegression(class_weight='balanced', solver='newton-cholesky',
                                   max_iter=2000, tol=1e-8, C=c).fit(train, y[a])
        p, q = model.predict_proba(train)[:,1], model.predict_proba(valid)[:,1]
        result[str(c)] = dict(train=h.metrics(y[a], p, .5), eval=h.metrics(y[b], q, .5),
                              predictions=q.tolist())
    h.write(file, result)
    return result


def fold_fit(task, atlas, fold, bank, roster, compressed, profile,
             *, fits_root=FIT_ROOT, report=state, checkpoints=False):
    indices = np.asarray(roster['views'][atlas])
    available = np.isin(np.arange(len(roster['y'])), indices)
    lookup = np.searchsorted(indices, np.arange(len(available)))
    y, folds, sites, keys = [np.asarray(roster[key]) for key in ('y','fold','site','keys')]
    train_ids = np.flatnonzero(folds != fold)
    test_ids = np.flatnonzero(folds == fold)
    y, sites = y[indices], sites[indices]
    dest = fits_root / task / atlas / f'fold{fold}'
    result_path = dest / 'fold.private.json'
    if result_path.exists():
        return h.read(result_path)
    dest.mkdir(parents=True, exist_ok=True)
    choices = {p: [] for p in DROPOUT}
    grid_scores = {str(c): np.full(len(indices), np.nan) for c in h.CS} if compressed else {}
    parts = h.inner_partition(train_ids, np.asarray(roster['y']), keys)
    for split, (a, b) in enumerate(parts):
        a, b = (lookup[ix[available[ix]]] for ix in (a, b))
        x, train, val, local = split_features(bank, a, b, compressed)
        for p in DROPOUT:
            report('fitting', task=task, atlas=atlas, fold=fold+1, inner_fold=split+1,
                  dropout=p, profile=profile)
            path = dest / f'inner{split}' / f'p{p:g}'
            choices[p].append(fit(x, y[local], sites[local], train, val, p,
                                  11+10*fold+split, path, checkpoints=checkpoints))
        if compressed:
            for c, result in lr_scores(x, y[local], train, val, h.CS, dest/f'inner{split}/lr.private.json').items():
                grid_scores[c][b] = result['predictions']
    dropout = min(DROPOUT, key=lambda p: np.mean([r['val_loss'] for r in choices[p]]))
    epochs = int(median(r['best_epoch'] for r in choices[dropout]))
    a, b = (lookup[ix[available[ix]]] for ix in (train_ids, test_ids))
    x, train, test, local = split_features(bank, a, b, compressed)
    report('refitting', task=task, atlas=atlas, fold=fold+1, dropout=dropout,
          epochs=epochs, profile=profile)
    refit = fit(x, y[local], sites[local], train, test, dropout, 11+10*fold+3,
                dest/'refit', epochs=epochs, inner=False, checkpoints=checkpoints)
    result = dict(indices=indices[b].tolist(), h2=refit['predictions'], dropout=dropout,
                  epochs=epochs, outer_evaluation=refit['outer_evaluation'])
    if compressed:
        best_c = max(h.CS, key=lambda c: auc(y[a], grid_scores[str(c)][a], sites[a]))
        lr = lr_scores(x, y[local], train, test, [best_c], dest/'refit/lr.private.json')
        result['h1'] = lr[str(best_c)]['predictions']
        result['h1_c'] = best_c
    h.write(result_path, result)
    return result


def profile_full_width():
    file = ROOT / 'profile.json'
    if file.is_file():
        return h.read(file)
    folder = ROOT/'private/asd'
    roster = h.read(folder/'ready.json')
    bank = np.load(folder/'CC200.npy', mmap_mode='r', allow_pickle=False)
    indices = np.asarray(roster['views']['CC200'])
    y, folds, sites, keys = (np.asarray(roster[key])[indices] for key in ('y','fold','site','keys'))
    outer_train = np.flatnonzero(folds != 0)
    train, val = h.inner_partition(outer_train, y, keys)[0]
    width = bank.shape[1]*bank.shape[2]
    state('profiling', task='asd', atlas='CC200', width=width)
    start = time.monotonic()
    try:
        fit(bank.reshape(len(bank), width), y, sites, train, val, DROPOUT[0], 11,
            None, epochs=2)
        epoch_seconds = (time.monotonic()-start)/2
        # Scale by cohort times feature width and reserve the full epoch cap.
        work = sum(np.prod(np.load(p, mmap_mode='r', allow_pickle=False).shape)
                   for t in TASKS for p in (ROOT/'private'/t).glob('*.npy'))
        equivalent_atlases = work/np.prod(bank.shape)
        fits = equivalent_atlases*5*(3*len(DROPOUT)+1.5)
        upper_hours = epoch_seconds*EPOCHS*fits/3600
        use_pca = upper_hours > 7
        result = dict(mode='pca64' if use_pca else 'full', seconds_per_epoch=epoch_seconds,
                      upper_hours=upper_hours, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                      rule='full_width_worst_case_over_7h' if use_pca else 'full_width_feasible',
                      threads=THREADS, batch=BATCH, patience=PATIENCE, max_epochs=EPOCHS)
    except (MemoryError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and not any(
                marker in str(exc).lower() for marker in ('allocate memory','out of memory','can\'t allocate')):
            raise
        result = dict(mode='pca64', rule='profile_memory_error', threads=THREADS,
                      batch=BATCH, patience=PATIENCE, max_epochs=EPOCHS)
    h.write(file, result)
    return result


def export_curves(task, atlases, original, fits_root=FIT_ROOT, output='mlp', hyper=DROPOUT,
                  output_root=ROOT):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = []
    for atlas in atlases:
        for file in sorted((fits_root/task/atlas).glob('fold*/*/**/curve.json')):
            fold, split, *rest = file.parent.relative_to(fits_root/task/atlas).parts
            dropout = rest[0].removeprefix('p') if rest else str(
                h.read(fits_root/task/atlas/fold/'fold.private.json')['dropout'])
            for row in h.read(file):
                for part in ('train','validation'):
                    if part in row:
                        data.append(dict(atlas=atlas, fold=int(fold[4:])+1, split=split, dropout=dropout,
                                         epoch=row['epoch'], partition=part, **row[part]))
    assert data and any(row['partition']=='validation' for row in data)
    root = output_root / 'curves'
    root.mkdir(parents=True, exist_ok=True)
    h.table(root / (task+'-'+output+'.csv'), data)
    h.write(root / (task+'-h1-endpoints.json'), original['history'])
    fig, axes = plt.subplots(len(atlases), 2, figsize=(10, 3*len(atlases)), squeeze=False, layout='constrained')
    for i, atlas in enumerate(atlases):
        for j, p in enumerate(hyper):
            ax = axes[i][j]
            selected = [r for r in data if r['atlas']==atlas and float(r['dropout'])==p and r['split']!='refit']
            for part, color in (('train','tab:blue'),('validation','tab:orange')):
                for index, group in enumerate(sorted({(r['fold'],r['split']) for r in selected})):
                    rows = [r for r in selected if r['partition']==part and (r['fold'],r['split'])==group]
                    ax.plot([r['epoch'] for r in rows],[r['loss'] for r in rows],
                            color=color, alpha=.32, label=part if index == 0 else None)
            parameter = 'dropout' if output=='mlp' else 'K'
            ax.set(title=f'{task.upper()} | {atlas} | {parameter} {p:g}', xlabel='Epoch', ylabel='Balanced BCE')
            ax.legend(frameon=False)
    fig.savefig(root / (task+'-'+output+'.png'), dpi=150)
    plt.close(fig)
    return len(data)


def run_task(task, profile):
    output = ROOT/'results'/(task+'.json')
    if output.is_file():
        return
    folder = ROOT/'private'/task
    roster = h.read(folder/'ready.json')
    h1_path = D/'eval'/TAG/(task+'.private.json')
    original = h.read(h1_path)
    assert f.digest(h1_path) == roster['prediction_sha']
    compressed = profile['mode']=='pca64'
    scores = {tag: np.full(TASKS[task], np.nan) for tag in ('h1','h2')}
    choices = []
    for atlas in roster['atlas_order']:
        bank = np.load(folder/(atlas+'.npy'), mmap_mode='r', allow_pickle=False)
        for fold in range(5):
            r = fold_fit(task, atlas, fold, bank, roster, compressed, profile)
            choices.append({k: r[k] for k in ('dropout','epochs')})
            for tag in ('h1','h2') if compressed else ('h2',):
                ix = np.asarray(r['indices'])
                pick = ~np.isfinite(scores[tag][ix])
                scores[tag][ix[pick]] = np.asarray(r[tag])[pick]
    scores['h1_native'] = np.asarray(original['p'])
    if not compressed:
        scores['h1'] = scores['h1_native']
    assert all(np.isfinite(v).all() for v in scores.values())
    predictions = {k: {**roster, 'p': v.tolist()} for k,v in scores.items()}
    metrics = {k: task_metrics(row,row['p']) for k,row in predictions.items()}
    same = h.read(D/'eval'/TAG/(task+'.json'))
    np.testing.assert_allclose(metrics['h1_native'][:2],[same['auc'],same['acc']], rtol=0, atol=1e-12)
    a, b = predictions['h2'], predictions['h1']
    contrast = (metrics['h2'] - metrics['h1']).tolist()
    ci = paired_metrics(a,b)
    private = {k: roster[k] for k in ('keys','y','fold','site','checkpoint')}
    h.write(folder/'predictions.private.json', dict(private, predictions={k:v.tolist() for k,v in scores.items()}))
    curve_n = export_curves(task, roster['atlas_order'], original)
    h.write(output, dict(n=TASKS[task], model=TAG, checkpoint=roster['checkpoint'], profile=profile,
                         metrics={k:v.tolist() for k,v in metrics.items() if k!='h1_native' or compressed},
                         delta=contrast[:2], ci95=ci[:2], choices=choices,
                         coverage={k:len(v) for k,v in roster['views'].items()}, curve_rows=curve_n))


def main():
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(THREADS)
    with (ROOT/'fit.lock').open('a') as lock, threadpool_limits(limits=THREADS):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while not all((ROOT/'private'/t/'ready.json').is_file() for t in TASKS):
                state('waiting_features')
                pid = int((ROOT/'features.pid').read_text())
                proc = Path('/proc')/str(pid)/'cmdline'
                if not proc.is_file() or b'head1207_features.py' not in proc.read_bytes():
                    if all((ROOT/'private'/t/'ready.json').is_file() for t in TASKS):
                        break
                    raise RuntimeError('Frozen feature export stopped before all three receipts')
                time.sleep(15)
            profile = profile_full_width()
            for task in TASKS:
                run_task(task, profile)
            state('complete', profile=profile)
        except Exception as exc:
            state('failed', error=type(exc).__name__)
            raise


if __name__ == '__main__':
    main()
