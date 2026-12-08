"""Build aggregate-only fold and site tables on the server from archived predictions."""
import csv
import json
from pathlib import Path
import numpy as np
from sites_full import B, c, five

TASKS = ('asd', 'adhd', 'sz_cobre', 'sz_ucla', 'sz_pooled')
MET = ('AUROC', 'ACC', 'sensitivity', 'specificity')
TITLES = {
    'width': '输入方案和模型宽度如何影响分类？',
    'depth': '在同一种输入下，层数如何影响分类？',
    'edges': '可见边置零与保留全部非对角边，对下游分类有何影响？',
    'factors': '网络投影、轮廓可见标记和边属性各有什么影响？',
    'readout': '相同人员上，池化方式和分类头如何影响分类？',
    'all': '已完成冻结分类的各组在各任务上表现如何？',
    'seeds': 'E2 和 D512-2L 的结果在三个训练种子间波动多大？',
}
OUT = B / 'seeds29/tables'
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def vector(result):
    return np.array([result[k] for k in MET])


def summarize(model, task, n, protocol, folds):
    values = np.array(folds)
    return (model, task, protocol, int(n), values.mean(0),
            values.std(0, ddof=1) if len(folds) > 1 else None)


def arch(arm):
    report = read(B / 'reports' / f'allmetrics-{arm}.json')
    base = c.BASE if arm.startswith('V4_') else B
    result = []
    for task in TASKS:
        rows = read(c.PRIVATE / (task + '.json'))
        y = np.array([r['y'] for r in rows])
        probs, hard = np.zeros(len(y)), np.zeros(len(y), bool)
        seen = np.zeros(len(y), int)
        folds = []
        for i in range(5):
            with np.load(base / 'private' / arm / task / f'fold{i}.npz') as z:
                tr, te = z['tr'], z['te']
                np.testing.assert_array_equal(tr, np.setdiff1d(np.arange(len(y)), te))
                assert len(te) == len(set(te)) and np.isfinite(z['test']).all()
                cut = c.youden(y[tr], z['inner'])
                probs[te], hard[te] = z['test'], z['test'] >= cut
                folds.append(vector(five(y[te], probs[te], hard[te])))
                seen[te] += 1
        assert (seen == 1).all()
        np.testing.assert_allclose(vector(five(y, probs, hard)), vector(report[task+'-fivefold']), atol=1e-12, rtol=0)
        result.append(summarize(arm, task, len(y), '5-fold', folds))
    site = report['asd-original']
    result.append(summarize(arm, 'asd', site['n'], 'UM_1+YALE', [vector(site)]))
    return result


def readouts():
    results = []
    for arm in ('E2', 'D1024-2L'):
        for task in TASKS:
            src = read(B / 'slots45' / arm / (task + '.json'))
            for method, protocols in src.items():
                for protocol, target in protocols.items():
                    path = B/'private/probabilities/slots45'/arm/task/protocol/(method+'.csv')
                    with path.open() as f:
                        rows = list(csv.DictReader(f))
                    y = np.array([int(r['y']) for r in rows])
                    p = np.array([float(r['prob']) for r in rows])
                    split = np.array([int(r['fold']) for r in rows])
                    assert len(rows) == len({r['person'] for r in rows}) == target['n']
                    name = arm + ' / ' + method
                    if protocol != 'fivefold':
                        from sklearn.metrics import roc_auc_score
                        np.testing.assert_allclose(roc_auc_score(y,p), target['AUROC'], rtol=0, atol=1e-12)
                        results.append(summarize(name, task, len(y), 'UM_1+YALE', [vector(target)]))
                        continue
                    cuts = read(B/'seeds29/replay'/arm/f'{task}-{method}-{protocol}-cuts.json')
                    assert set(split) == set(range(5)) and len(cuts) == 5
                    h = p >= np.array(cuts)[split]
                    np.testing.assert_allclose(vector(five(y,p,h)),vector(target),rtol=0,atol=1e-12)
                    folds = [vector(five(y[split==i],p[split==i],h[split==i])) for i in range(5)]
                    results.append(summarize(name, task, len(y), '5-fold', folds))
    return results


def emit(key, rows):
    headers = ['Model / Readout','Task','Evaluation','N','AUC ↑','ACC ↑','SEN ↑','SPE ↑']
    csv_rows, md_rows = [], []
    rows = sorted(rows, key=lambda row: (row[2] != '5-fold', TASKS.index(row[1])))
    for arm, task, protocol, n, means, sd in rows:
        prefix = [arm,task,protocol,n]
        csv_rows.append(prefix + [f'{m:.8f} ± {s:.8f}' if sd is not None else f'{m:.8f}'
                                  for m,s in zip(means, sd if sd is not None else [0]*4)])
        md_rows.append(prefix + [f'{m:.4f} ± {s:.4f}' if sd is not None else f'{m:.4f}'
                                 for m,s in zip(means, sd if sd is not None else [0]*4)])
    with (OUT/(key+'.csv')).open('w',newline='') as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(headers);w.writerows(csv_rows)
    lines=['# '+TITLES[key], '', '各指标范围 0–1。五折各算一次，等权平均 ± 样本标准差（分母 4）。ASD 内部留站只评一次。阈值由各自训练侧的内层预测确定。']
    if key=='seeds': lines[2]='每种方法各有三个训练种子（11、12、13）。每个种子的五折先取等权均值，再报跨种子均值 ± 样本标准差（分母 2）。留站也按三个单值汇总。'
    if key=='readout': lines += ['', 'mean 为全部脑区平均，slots 为 45 槽展开，flat 为主图谱逐脑区展开。无 MLP 后缀的行为 LR。MLP 后缀为 dropout 概率。平均池化原登记只测 LR。池化对照按多图谱齐备的人取交集，人数见 N 列。']
    def line(row):return '| '+' | '.join(map(str,row))+' |'
    from itertools import groupby
    task_titles = dict(asd='ASD', adhd='ADHD', sz_cobre='COBRE', sz_ucla='UCLA', sz_pooled='SZ 合并')
    for (task, protocol), group in groupby(md_rows, lambda r:(r[1],r[2])):
        lines += ['', '## '+task_titles[task]+' · '+protocol, '', line(headers), line(['---']*len(headers))]
        lines.extend(line(r) for r in group)
    (OUT/(key+'.md')).write_text('\n'.join(lines)+'\n')


def main():
    import sys
    if sys.argv[1]=='readout':
        emit('readout', readouts())
        return
    arms = sorted(p.stem.removeprefix('allmetrics-') for p in (B/'reports').glob('allmetrics-*.json'))
    bank = {a:arch(a) for a in arms}
    groups={'width':['E2','E22','D512-2L','D1024-2L'], 'depth':['E1','E2','V4_11','D1024-1L','D1024-2L'],
            'factors':['D1024-2L','D1024-raw','C28-profile','C28-edge'], 'all':arms}
    if 'C28-full' in bank:
        groups['edges'] = ['D1024-2L', 'C28-edge', 'C28-full']
    for key, group in groups.items(): emit(key,[r for a in group for r in bank[a]])
    if all(f'{a}-seed{s}' in bank for a in ('E2','D512-2L') for s in (12,13)):
        summary=[]
        for a in ('E2','D512-2L'):
            for rows in zip(bank[a],bank[a+'-seed12'],bank[a+'-seed13']):
                assert len({r[1:4] for r in rows})==1
                _,task,protocol,n,*_=rows[0]
                summary.append(summarize(a,task,n,protocol,[r[4] for r in rows]))
        emit('seeds',summary)


if __name__=='__main__':main()
