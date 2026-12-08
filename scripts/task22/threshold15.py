"""Task 22 §15. Select thresholds on training OOF scores, with no encoder training."""
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0, str(Q))

import numpy as np
from sklearn.metrics import roc_curve

from common116 import native_lr, task_metrics
from external16.protocol import digest, read, write
from head1207_common import inputs
from native import auc
from task22.registry import MODEL, OUT

TASKS = ('asd', 'adhd', 'ucla')
KINDS = ('H1', 'Pearson', 'random')
RULES = ('0.5', 'youden', 'screen')
PRIVATE = D/'private'/'threshold15'
BANKS = D/'private'/'representations'


def rates(y, p, cutoff):
    pos = y == 1
    neg = ~pos
    assert pos.any() and neg.any()
    predicted = p >= cutoff
    sen = predicted[pos].mean()
    spe = (~predicted[neg]).mean()
    return np.array([(predicted == y).mean(), (sen+spe)/2, sen, spe])


def choose(y, p):
    assert p.shape == y.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    if len(np.unique(y)) != 2:
        return dict.fromkeys(RULES) | {'0.5': .5}
    pos, neg = int((y==1).sum()), int((y==0).sum())
    fpr, tpr, cuts = roc_curve(y, p, drop_intermediate=False)
    assert np.isinf(cuts[0])
    cuts[0] = np.nextafter(p.max(), np.inf)
    tp = np.rint(tpr*pos).astype(int)
    tn = neg - np.rint(fpr*neg).astype(int)
    # Thresholds are descending. Integer objectives make ties exact.
    j = int(np.argmax(neg*tp + pos*tn))
    valid = np.flatnonzero(10*tp >= 7*pos)
    s = int(valid[np.argmax(tn[valid])]) if len(valid) else None
    return {'0.5': .5, 'youden':float(cuts[j]), 'screen':float(cuts[s]) if s is not None else None}


def bind_prediction(path, ref):
    row = read(path)
    assert all(ref[k]==row[k] for k in ('keys','y','fold','site'))
    return row


def bind_dev(task):
    private, roster, ref, _ = inputs(task)
    files = {'H1':private/'H1.private.json',
             'Pearson':Q/'task14-r'/'scores'/'B11'/f'{task}.private.json',
             'random':BANKS/f'{task}-oof.json'}
    saved = {k: bind_prediction(path, ref) for k,path in files.items()}
    pred = {'H1':ref['p'], 'Pearson':saved['Pearson']['p']['raw'],
            'random':saved['random']['p']['random/output']}
    history = {'H1':saved['H1']['fit'], 'Pearson':saved['Pearson']['logs']['raw']}
    np.testing.assert_allclose(saved['H1']['p'],ref['p'],atol=1e-8,rtol=0)
    return roster,ref,pred,history,files


def selected(log):
    return {r['fold']:r['C'] for r in log if r['split']==3}


def recover(task, roster, ref, model, history, outer):
    y, site, fold, keys = (np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    feature = {'H1':f'{MODEL}/output', 'Pearson':'pearson', 'random':'random/output'}[model]
    combined = np.full((5,len(y)), np.nan)
    replay = np.full(len(y), np.nan)
    used = {}
    for atlas in roster['atlas_order']:
        available = np.isin(np.arange(len(y)), roster['views'][atlas])
        with np.load(BANKS/f'{task}-{atlas}.npz', allow_pickle=False) as cached:
            pred, inside, log = native_lr(cached[feature],y,site,fold,keys,keys,available)
        used[atlas] = selected(log)
        if model in history:
            assert used[atlas] == selected(history[model][atlas]), (task,model,atlas)
        np.copyto(replay, pred, where=np.isnan(replay)&np.isfinite(pred))
        np.copyto(combined, inside, where=np.isnan(combined)&np.isfinite(inside))

    np.testing.assert_allclose(replay,outer,atol=1e-8,rtol=0,err_msg=f'{task} {model}')
    np.testing.assert_array_equal(task_metrics(ref,replay),task_metrics(ref,outer))
    np.testing.assert_array_equal(np.isfinite(combined), fold[None,:]!=np.arange(5)[:,None])
    return combined, used, float(np.max(np.abs(replay-outer)))


def dev_summary(y, site, fold, inner, outer):
    rows = []
    for k, vec in enumerate(inner):
        tr, te = fold!=k, fold==k
        cut = choose(y[tr],vec[tr])
        fold_auc = auc(y[te],outer[te],site[te])
        for rule,t in cut.items():
            row = dict(fold=k+1, rule=rule, threshold=t, n_test=int(te.sum()), n_inner=int(tr.sum()),
                       AUC=float(fold_auc))
            if t is not None:
                inner_rates = rates(y[tr],vec[tr],t)
                row.update(inner_SEN=float(inner_rates[2]), inner_SPE=float(inner_rates[3]))
                row.update(zip(('ACC','BA','SEN','SPE'),rates(y[te],outer[te],t).tolist(),strict=True))
            rows.append(row)
    return rows


def development():
    for task in TASKS:
        result = OUT/f'threshold15-{task}.json'
        if result.is_file() and read(result).get('state')=='complete':
            continue
        roster,ref,probabilities,history,files = bind_dev(task)
        y,site,fold = (np.asarray(ref[k]) for k in ('y','site','fold'))
        models = {}
        for model, values in probabilities.items():
            print(task,model,'replaying archived LR',flush=True)
            outer = np.asarray(values)
            inner, used, error = recover(task,roster,ref,model,history,outer)
            private = dict(keys=ref['keys'],outer_fold=ref['fold'],y=ref['y'],source_sha256=digest(files[model]),
                           selected_c=used, p_outer=outer.tolist(), inner_oof=[
                               dict(indices=np.flatnonzero(fold!=k).tolist(), p=inner[k,fold!=k].tolist())
                               for k in range(5)])
            write(PRIVATE/f'{task}-{model}.private.json',private)
            models[model] = dict(replay_max_abs=error, rows=dev_summary(y,site,fold,inner,outer))
        write(result,dict(state='complete', n=len(y), models=models))


if __name__=='__main__':
    os.umask(0o077)
    development()
