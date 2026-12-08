"""Refresh human-readable summaries using only published, aggregate files."""
from curves import render
import csv
import json
from pathlib import Path

REPO=Path(__file__).resolve().parents[2];R=REPO/'reports';OUT=R/'nov24_grid'
TASKS=('asd','adhd','sz_cobre','sz_ucla','sz_pooled')
ARMS=('G1-25','G2-C1','G2-C2','G3','G2-C0','G1-50')
def read(p):return json.loads(p.read_text())
def tsv(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def fixed(deep=False):
    arm='deep_11' if deep else 'V4_11'
    p=R/('task33_depth' if deep else 'task33/main_table')
    h=[r for r in tsv(p/'epochs.tsv') if r['run']==arm]
    scores=tsv((p/'probe_metrics.tsv') if deep else (R/'task33_downstream/final/metrics.tsv'))
    probes={r['task']:{'AUROC':float(r['AUROC'])} for r in scores if r['arm']==arm and r['rule']=='youden'}
    assert len(h)==20 and set(probes)==set(TASKS)
    return dict(parameters=read(R/'task33_depth/decision.json')['parameters'] if deep else 11868289,
                epochs=[dict(epoch=i,REST2=float(r['REST2']),REST1=float(r['REST1']),overall217=float(r['v2.1_217'])) for i,r in enumerate(h,1)],probes=probes)
def table(arr):
    lines=['|模型|参数量|REST2 (%)|REST1 (%)|217 人 (%)|ABIDE|ADHD|COBRE|UCLA|SZ 合并|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in arr:
        if not r:lines.append('|'+name+'|待结果|—|—|—|—|—|—|—|—|');continue
        h=r['epochs'][-1];fields=[f"{r['parameters']:,}",*[f'{h[k]:.3f}' for k in ('REST2','REST1','overall217')],*[f"{r['probes'][t]['AUROC']:.4f}" if 'probes' in r else '待探针' for t in TASKS]]
        lines.append('|'+name+'|'+'|'.join(fields)+'|')
    return lines
def main():
    models={};curve=[]
    for arm in ARMS:
        for name in (arm,arm+'_recon'):
            path=OUT/(name+'.json')
            if path.exists():
                r=read(path);assert r['arm']==arm and [x['epoch'] for x in r['epochs']]==list(range(1,21))
                models[arm]=r;break
    baseline=fixed()
    lines=['# 11 月 24 日 GPU 筛选','','第 20 轮、种子 11；重建以个体偏差解释率计，五项分类读数为合并五折的 AUROC。','',
           '## G1 · 不同人数，固定 20 轮','',*table([('25% · 1,028 人',models.get('G1-25')),('50% · 2,057 人',models.get('G1-50')),('100% · 4,113 人',baseline)]),
           '','![各数据量的逐轮验证解释率](g1_curves.svg)\n\n[逐轮数据](curves.tsv)。人数与总更新数同时变化。','','## G2 · 实际参数量与成绩','',*table([
           ('L3 W256',models.get('G2-C0')),('L4 W384',models.get('G2-C1')),('L6 W384',models.get('G2-C2')),
           ('L4 W512',baseline),('L6 W512',fixed(True))]),'','## G3 · 25% 训练遮挡','',*table([('25%',models.get('G3')),('50%',baseline)])]
    g=models.get('G3',{})
    if g:
        lines+=['','六组的开发验证始终沿用固定 50% 掩膜。第 20 轮同人配对差，25% 减 50%，单位为百分点：','']
        lines += [f"- {k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k,v in g['G3_minus_V4_S2_pp'].items()]
    if 'probes' in g:
        lines+=['',f"五项平均 AUROC 差 {g['mean_gain']*100:+.3f} 点，区间下限大于零 {g['wins']}/5 项。三种子确认候选：{g['suggest_confirm']}。"]
    lines+=['','[评分规则](protocol.md) · [冻结训练行号及分层计数](subsets.json)']
    for arm,r in [('G1-100',baseline),*models.items()]:
        for h in r['epochs']:
            curve.append(dict(arm=arm,epoch=h['epoch'],**{k:h[k] for k in ('REST1','REST2','overall217')}))
    with (OUT/'curves.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=curve[0],delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(curve)
    sample=[r for r in curve if r['arm'].startswith('G1-')]
    (OUT/'g1_curves.svg').write_text(render(sample)+'\n')
    lines+=['','### G1 末五轮 REST2 波动','']
    for arm in ('G1-25','G1-50','G1-100'):
        last=[r['REST2'] for r in sample if r['arm']==arm and r['epoch']>=16]
        if last:lines.append(f'- {arm} 的第 16–20 轮为 {min(last):.3f}% 至 {max(last):.3f}%，末轮较第 16 轮变化 {last[-1]-last[0]:+.3f} 个百分点。')
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
