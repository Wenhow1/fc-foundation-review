"""Export group-level nested-CV summaries only."""
import csv
import json
import shutil
import time
from pathlib import Path
from statistics import mean,stdev

ROOT=Path('/root/autodl-tmp/fc/runs/arch25/slots116')
FIELDS=['Task','Evaluation','Readout','Mode','N','Task atlases','Train atlases','Test atlases','Test AUC ↑','ACC ↑','SEN ↑','SPE ↑','Train AUC','Train − test AUC','C by fold (boundary)']
TASKS=('asd','adhd','sz_cobre','sz_ucla','sz_pooled')


def collect():
    data=[];by_atlas=[]
    with (ROOT.parent/'cgrid30/public/cgrid.csv').open() as f:
        flat={(v['Task'],v['Evaluation']):v for v in csv.DictReader(f) if (v['Readout'],v['Head'])==('flat','LR9')}
    for task in TASKS:
        for protocol,nfold in [('fivefold',5)]+([('UM1-YALE',1)] if task=='asd' else []):
            ref=flat[task,protocol]
            for view in ('45','116'):
                d=ROOT/'private'/task/view
                for mode in sorted(p.name for p in d.iterdir()):
                    rr=[json.loads((d/mode/protocol/f'fold{i}.json').read_text()) for i in range(nfold)]
                    first=rr[0]
                    ids=[k for row in rr for k in row['person']]
                    assert len(set(ids))==len(ids)==int(ref['N'])
                    aa=first['atlases'];tr=first['train_atlases'];te=first['test_atlases']
                    if mode.startswith('leave-'):assert not set(te)&set(tr)
                    def fmt(vals):
                        return f'{mean(vals):.8f} ± {stdev(vals):.8f}' if len(vals)>1 else f'{vals[0]:.8f}'
                    prefix=[task,protocol,view,mode,len(ids),','.join(aa),','.join(tr),','.join(te)]
                    data.append(prefix+[fmt([r[k] for r in rr]) for k in ('AUC','ACC','SEN','SPE','train_AUC','gap')]+
                                [', '.join(f"{r['C']:g} ({r['position']})" for r in rr)])
                    if mode=='all':
                        for a in aa:
                            by_atlas.append(prefix[:3]+['all / per-atlas',len(ids),','.join(aa),','.join(tr),a,
                                fmt([r['per_atlas'][a] for r in rr])]+['']*6)
            data.append([task,protocol,'flat (cgrid)','primary',ref['N'],','.join(aa),aa[0],aa[0]]+
                        [ref[k] for k in FIELDS[8:14]]+[ref['C by fold (boundary)']])
    assert len(data)==42 and len(by_atlas)==26
    return data,by_atlas


def render():
    data,extra=collect()
    out=ROOT/'public';out.mkdir(exist_ok=True)
    with (out/'slots116.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(FIELDS);w.writerows(data+extra)
    def table(header,rows):
        return ['| '+' | '.join(map(str,r))+' |' for r in [header,['---']*len(header),*rows]]
    def compact(x):
        return ' ± '.join(f'{float(a):.4f}' for a in x.split(' ± '))
    lines=['# 45 公共区与 AAL116 统一读出','',
      'D1024-2L 种子 11，第 20 轮冻结。沿用 R4 的多图谱齐备人员、外折和内折，LOAO 对 ASD 与 SZ 合并额外执行。all 的训练者每个图谱各贡献一份样本，测试时在人内平均概率。primary 的训练与测试均限主图谱。LOAO 在训练及内层选参时完全排除指定图谱，仅在外层测试者的该图谱上计分。','',
      '45 列归属沿用已保存的 R4 表示及其 Gram 矩阵。116 列对应登记体积版 AAL 的 116 个互斥标签，按 FC 行序台账排列。每行是该源节点支持域落入各目标区的比例，每列除以所有节点的支持量之和后汇聚冻结表示；空槽向量置零并拼接空标志。输出长度分别为 46,125 和 118,900。','',
      'LR 网格为 0.0001 至 10000 的九个整十次幂，内三折按人选 C 与 Youden 阈值，五折各算指标后等权汇总为均值 ± 样本标准差。训练 AUC 在本折训练者上计算；差值按折配对相减。flat 参照直接引用 cgrid 的同人同折 LR9。','',
      '## 分类结果','']
    for task in TASKS:
        for protocol in ('fivefold','UM1-YALE'):
            rr=[v for v in data if v[:2]==[task,protocol]]
            if rr:
                lines+=['### '+task+' · '+protocol,'',f"人数 {rr[0][4]}。实际图谱 {rr[0][5]}。",'']+table(
                    ['Readout','Mode',*FIELDS[8:]],[[v[2],v[3],*[compact(x) for x in v[8:14]],v[14]] for v in rr])+['']
    lines+=['## 共同分类头在每个测试图谱上的 AUC','','同一批测试人员、同一分类头。分图谱计分时直接使用各图谱的预测概率；各图谱 AUC 的平均值与人内平均概率得到的 AUC 可能不同。','']+table(
        ['Task','Evaluation','Readout','Test atlas','AUC ↑'],[[v[0],v[1],v[2],v[7],compact(v[8])] for v in extra])+['']
    cov=list(csv.DictReader((ROOT/'coverage.csv').open()))
    assert len(cov)==26
    lines+=['## 源图谱覆盖及脑干节点','',
      '每格格式为总空槽数（皮层 / 皮层下 / 小脑）。45 槽三个分段的槽数为 17 / 16 / 12；AAL 按登记组织标签分为 78 / 12 / 26。平均归属为各源节点被目标覆盖的支持比例等权平均，零归属节点也计入。相同源节点与人群可作配对比较；空槽数本身不能证明两种目标覆盖等量的全脑组织。','',
      '脑干独立用 Harvard–Oxford sub-maxprob-thr25-2mm 体积图，配套 XML 中 Brain-Stem 索引 7，对应体积标签 8。每个源节点有至少 50% 的支持落在该掩膜才计数。体积或登记球形源使用体素或采样点；HCP 原生皮层是表面，按登记灰质点权重，只有体积灰质点可以命中脑干。无支持的行不能判为脑干。相关文件哈希与来源见覆盖脚本。[FSL 图谱说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/other/datasets.html) · [Harvard–Oxford 发布包](https://www.nitrc.org/frs/download.php/9902/HarvardOxford.tgz)','']
    def empty(v,k):
        return f"{v['empty'+k]} ({v[k+'_cortex']}/{v[k+'_subcortex']}/{v[k+'_cerebellum']})"
    lines+=table(['源格','节点','45 空槽','116 空槽','45 / 116 平均归属','脑干节点 ≥50%'],
        [[v['cell'],v['n_roi'],empty(v,'45'),empty(v,'116'),f"{float(v['mean_assign45']):.3f} / {float(v['mean_assign116']):.3f}",v['brainstem_ge50']]
         if v['status']=='measured' else [v['cell'],v['n_roi'],'待原掩膜','待原掩膜','待核','待核'] for v in cov])
    lines+=['','[完整分类 CSV](slots116.csv) · [26 格覆盖 CSV](slots116_coverage.csv) · [flat 对照来源](cgrid.md)']
    (out/'slots116.md').write_text('\n'.join(lines)+'\n')
    shutil.copyfile(ROOT/'coverage.csv',out/'slots116_coverage.csv')


if __name__=='__main__':
    while True:
        n=len(list((ROOT/'private').glob('*/*/*/*/fold*.json')))
        errors=[p.name for p in ROOT.glob('*.log') if p.name!='summary.log' and 'Traceback (most recent call last)' in p.read_text()]
        if errors:raise RuntimeError(errors)
        # Five tasks x five folds plus one ASD site, two targets x two main modes;
        # ASD and pooled SZ add two held-out atlases for each target.
        if n==148:break
        (ROOT/'status.json').write_text(json.dumps(dict(stage='running',folds=n,total=148)))
        time.sleep(15)
    render()
    (ROOT/'status.json').write_text(json.dumps(dict(stage='verified',folds=n,rows=68)))
