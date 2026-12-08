import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT=Path('/root/autodl-tmp/fc/runs/arch25/heads29')
METRICS=['AUC','ACC','SEN','SPE','train_AUC','gap']


def render():
    records=[json.loads(p.read_text()) for p in sorted((ROOT/'aggregate').glob('*/*.json'))]
    assert len(records)==84 and len({(r['task'],r['view'],r['head'],r['protocol']) for r in records})==84
    headers=['Encoder','Task','Evaluation','Readout','Head','N','Test AUC ↑','ACC ↑','SEN ↑','SPE ↑','Train AUC','Train − test AUC','LR C by fold (boundary)']
    lines=['# 分类头的训练与测试差距','',
           'D1024-2L，种子 11，第 20 轮。使用周二 R4 多图谱交集和相同折。flat 为主图谱展开，slots 为 45 槽展开。同一受试者的各图谱留在同一折，45 槽在受试者内平均预测概率。','',
           '五折先逐折计分，再取等权均值 ± 样本标准差。差值先在同一折内用训练 AUC 减测试 AUC。训练 AUC 来自最终分类头在本折训练者上的拟合。ASD 留站单独计分。阈值和早停均来自训练侧，MLP 与线性 dropout 头复用原 R4 的训练折坐标表示、AdamW（学习率 0.001、weight decay 0.01）、三折内层、最多 100 轮、耐心 10 轮和内层最佳轮次的中位数。','',
           'LR 的 C 网格为 0.01、1、100。lower、upper 表示下、上边界。文末逐折列出 LR 的训练与测试 AUC。','']
    out=ROOT/'public';out.mkdir(exist_ok=True)
    def row(cells):return '| '+' | '.join(map(str,cells))+' |'
    def table(names):return [row(names),row(['---']*len(names))]
    lr=[]
    with (out/'heads.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(headers+['LR train AUC by fold','LR test AUC by fold'])
        for task in ('asd','adhd','sz_cobre','sz_ucla','sz_pooled'):
            for protocol in ('fivefold','UM1-YALE'):
                group=[r for r in records if r['task']==task and r['protocol']==protocol]
                if not group:continue
                assert len(group)==14
                lines+=['## '+task+' · '+protocol,'']+table(headers)
                for r in group:
                    folds=r['folds'];assert len(folds)==(5 if protocol=='fivefold' else 1)
                    prefix=[r['encoder'],task,protocol,r['view'],r['head'],r['n']]
                    def cell(k,digits):
                        v=[a[k] for a in folds]
                        return f'{mean(v):.{digits}f} ± {stdev(v):.{digits}f}' if len(v)>1 else f'{v[0]:.{digits}f}'
                    Cs='';train='';test=''
                    if r['head']=='LR':
                        Cs=', '.join(f"{a['C']:g} ({a['boundary']})" for a in folds)
                        train=', '.join(f"{a['train_AUC']:.8f}" for a in folds)
                        test=', '.join(f"{a['AUC']:.8f}" for a in folds)
                        for a in folds:lr.append([task,protocol,r['view'],a['fold'],a['C'],a['boundary'],f"{a['train_AUC']:.5f}",f"{a['AUC']:.5f}"])
                    lines.append(row(prefix+[cell(k,4) for k in METRICS]+[Cs]))
                    writer.writerow(prefix+[cell(k,8) for k in METRICS]+[Cs,train,test])
                lines.append('')
    lines+=['## LR 逐折复核','']+table(['Task','Evaluation','Readout','Fold','C','Grid position','Train AUC','Test AUC'])+[row(v) for v in lr]
    (out/'heads.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':render()
