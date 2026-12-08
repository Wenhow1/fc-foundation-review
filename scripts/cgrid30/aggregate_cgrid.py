"""Release aggregate rows only after reference checks and all 130 held-out folds."""
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean,stdev

import numpy as np
from sklearn.metrics import roc_auc_score
from fit import ROOT,ARM,SIZES,r


def render():
    output=[]
    for task in SIZES:
        original=json.loads((r.b/'slots45'/ARM/(task+'.json')).read_text())
        for protocol,count in [('fivefold',5)]+([('UM1-YALE',1)] if task=='asd' else []):
            for view in ('flat','slots','mean'):
                for label in (('LR3','LR9','PCA9') if view!='mean' else ('LR3','LR9')):
                    mode='PCA' if label=='PCA9' else 'LR'
                    paths=[ROOT/'private'/task/view/mode/protocol/f'fold{i}.json' for i in range(count)]
                    items=[json.loads(p.read_text()) for p in paths]
                    folds=[d['results'][label] for d in items]
                    people=[i for d in items for i in d['person']]
                    assert len(set(people))==len(people)==(156 if protocol=='UM1-YALE' else SIZES[task])
                    if label=='LR3':
                        y=np.concatenate([d['y'] for d in items])
                        p=np.concatenate([f['prob'] for f in folds])
                        ref=original[view][protocol]
                        assert roc_auc_score(y,p)==ref['AUROC'],(task,view,protocol,'reference AUC mismatch')
                        saved=r.b/'private/probabilities/slots45'/ARM/task/protocol/(view+'.csv')
                        with saved.open() as stream: rec={row['person']:row for row in csv.DictReader(stream)}
                        assert set(rec)==set(people)
                        for i, (d,f) in enumerate(zip(items,folds)):
                            assert f['C']==ref['losses'][i]['C']
                            for person,prob,target in zip(d['person'],f['prob'],d['y']):
                                row=rec[person]
                                assert (float(row['prob']),int(row['y']),int(row['fold']))==(prob,target,i)
                    def fmt(k):
                        vals=[f[k] for f in folds]
                        return f'{mean(vals):.8f} ± {stdev(vals):.8f}' if count>1 else f'{vals[0]:.8f}'
                    def describe(f):
                        if f['k'] is None:return ''
                        requested='lower' if f['k']==16 else 'upper' if f['k']==256 else 'interior'
                        return f"{f['k']} ({requested}; feasible {f['k_boundary']})"
                    output.append([ARM,task,protocol,view,label,len(people),*[fmt(k) for k in ['AUC','ACC','SEN','SPE','train_AUC','gap']],
                         ', '.join(f"{f['C']:g} ({f['C_boundary']})" for f in folds),
                         ', '.join(map(describe,folds)) if mode=='PCA' else '—'])
    assert len(output)==48
    for row in output:row.extend(['—','—','—'])
    for task in SIZES:
        for protocol,count in [('fivefold',5)]+([('UM1-YALE',1)] if task=='asd' else []):
            folder=ROOT/'private-node'/task/protocol
            items=[json.loads((folder/f'fold{i}.json').read_text()) for i in range(count)]
            people=[k for item in items for k in item['person']]
            assert len(set(people))==len(people)==(156 if protocol=='UM1-YALE' else SIZES[task])
            for i,item in enumerate(items):
                baseline=json.loads((ROOT/'private'/task/'flat/LR'/protocol/f'fold{i}.json').read_text())
                assert (item['person'],item['y'])==(baseline['person'],baseline['y'])
            for view in ('flat','slots'):
                for d in (8,16,32,64,128):
                    folds=[item['results'][f'{view}-{d}'] for item in items]
                    def summary(k):
                        v=[f[k] for f in folds]
                        return f'{mean(v):.8f} ± {stdev(v):.8f}' if count>1 else f'{v[0]:.8f}'
                    assert all(0<=f['variance']<=1+1e-12 for f in folds)
                    output.append([ARM,task,protocol,view,f'PCA-node{d}+LR9',len(people),
                        *[summary(k) for k in ['AUC','ACC','SEN','SPE','train_AUC','gap']],
                        ', '.join(f"{f['C']:g} ({f['C_boundary']})" for f in folds),'—',d,
                        summary('variance'),', '.join(f"{f['variance']:.8f}" for f in folds)])
    assert len(output)==108
    output.sort(key=lambda row:(list(SIZES).index(row[1]),row[2]!='fivefold',('flat','slots','mean').index(row[3])))
    headers=['Encoder','Task','Evaluation','Readout','Head','N','Test AUC ↑','ACC ↑','SEN ↑','SPE ↑','Train AUC','Train − test AUC','C by fold (boundary)','k by fold (requested; feasible boundary)','Fixed node d','Node PCA variance retained','Node PCA variance by fold']
    dest=ROOT/'public';dest.mkdir(exist_ok=True)
    with (dest/'cgrid.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(headers);writer.writerows(output)
    lines=['# 扩展 LR 正则网格与 PCA 降维','',
           'D1024-2L，种子 11，第 20 轮冻结。R4 多图谱交集与既有外五折、ASD 内部留站不变。flat 为主图谱展开；slots 和 mean 分别为 45 槽展开和全脑平均。多图谱是同一人的多份输入，在同一折中，预测概率在人内平均。','',
           'LR3 沿用 [heads.md](heads.md) 的三值网格 0.01、1、100。mean 的三值参照来自原 R4。逐人核对存档概率、标签、折号和原选 C。LR9 仅将 C 扩为 0.0001 至 10000 的九个整十次幂。PCA9 在 LR9 上增加逐列标准化与不白化 PCA，因此该对照包含这两项处理。','',
           '每个内折仅用内训练人员的所有视图拟合标准化及 PCA，以内层折外概率合并的 AUC 选参，Youden 阈值也只用这组内层概率；外训练人员全体重拟后预测外折或留站。标准差为零的列中心化为零。k 的候选是 16、32、64、128、256，只考虑所有内折都可支持的数值秩。同分依次取较小 k、较小 C。','',
           'PCA-node 在训练人员所有登记图谱的所有 ROI 上按节点等权拟合一个 1024 维标准化器与一套 PCA 方向；flat 和 slots 共用。各内折重拟，外训练折最终重拟。每个 d 单列，只选 C。ASD 主图谱为 AAL116，其余四项为 Power264。slots 为 45×d 加 45 位空标记，空槽在投影后置零。方差比例为外训练折标准化节点的累计解释方差，占比范围 0–1。','',
           '五折指标为逐折等权均值 ± 样本标准差；训练减测试 AUC 先在同折相减。留站报单值。C 的边界按相应网格判断；k 同时标出原登记网格边界及该折可行网格边界。折内选择顺序与 CSV 一致。','']
    prev=None
    for row in output:
        key=tuple(row[1:3])
        if key!=prev:
            lines+=['','## '+' · '.join(key),'','| '+' | '.join(headers[3:])+' |','| '+' | '.join(['---']*len(headers[3:]))+' |']
            prev=key
        cells=[str(i) for i in row[3:]]
        for j in range(3,9):cells[j]=' ± '.join(f'{float(v):.4f}' for v in cells[j].split(' ± '))
        lines.append('| '+' | '.join(cells)+' |')
    (dest/'cgrid.md').write_text('\n'.join(lines)+'\n')
    r.write(ROOT/'status.json',dict(stage='verified',rows=len(output),fold_files=130,node_fold_files=26))


if __name__=='__main__':
    while True:
        fails=[p.name for p in ROOT.glob('*.log') if p.name!='report.log' and 'Traceback (most recent call last)' in p.read_text()]
        n=len(list((ROOT/'private').glob('*/*/*/*/fold*.json')))
        if fails:
            r.write(ROOT/'status.json',dict(stage='needs attention',logs=fails,fold_files=n))
            sys.exit(1)
        m=len(list((ROOT/'private-node').glob('*/*/fold*.json')))
        if n==130 and m==26:break
        r.write(ROOT/'status.json',dict(stage='running',fold_files=n,total=130,node_fold_files=m,node_total=26))
        time.sleep(15)
    render()
