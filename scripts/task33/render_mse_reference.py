"""Render the public aggregate report; optionally verify against two server-side audits."""
import csv
import json
import math
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
R=REPO/'reports'
OUT=R/'task33/mse_reference'
FIELDS=('REST1','REST2','v2.1_217')
def read(p): return json.loads(p.read_text())
def near(x,y): return math.isclose(x,y,abs_tol=1e-9,rel_tol=0)


def render(files):
    schema=read(R/'cross_scan_a/reconstruction.json')['overall']
    internal=read(R/'multiview_c5/screen/control.json')['history']
    eligible=internal['PCA-eligible/all']
    base=[*schema['mean']['mse'],internal['all']['baseline_MSE']]
    eligible_pca=eligible['baseline_MSE']*(1-eligible['PCA_E']/100)
    pca=[*schema['pca']['mse'],None]
    models={};Es={}
    with (R/'task33/main_table/epochs.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if row['epoch']=='20':
                Es[row['run']]=[float(row[k]) for k in FIELDS]
                models[row['run']]=[b*(1-e/100) for b,e in zip(base,Es[row['run']])]
    assert len(models)==9
    audit={};retest=None;maxdiff=0
    if files:
        for f in files:
            a=read(Path(f))
            assert all(near(x,y) for x,y in zip(base,a['baseline'])) and near(a['baseline'][3],eligible['baseline_MSE'])
            assert a['pca_people']==211 and a['pca_views']==666 and near(a['pca'][3],eligible_pca)
            assert all(near(x,y) for x,y in zip(pca[:2],a['pca'][:2]))
            for k,vals in a['models'].items():
                if k in audit:assert all(near(x,y) for x,y in zip(vals,audit[k]))
                audit[k]=vals
            if 'retest' in a:retest=a['retest']
        assert audit.keys()==models.keys() and retest is not None
        for k,vals in audit.items():
            models[k]=vals[:3]
            for m,b,e in zip(vals,base,Es[k]):
                err=abs(100*(1-m/b)-e);maxdiff=max(maxdiff,err);assert err<1e-8,(k,err)
    text=['# 任务 33 · 第 20 轮重建的原始 MSE 和重测参照','',
          '72 人按人等权、每人五套图谱等权。217 人按人等权、每人已有视图等权（672 个视图）。每张图先对被遮的严格上三角边计算 Pearson r 单位下的均方误差。三种子平均是三个模型误差的算术均值。','']
    if files:
        text.append(f'已从服务器保存的逐人误差直接汇总。以同口径群体平均 MSE 为分母，100 × (1 − MSE/分母) 对 27 项已发表解释率的最大绝对差为 {maxdiff:.3g} 个百分点。')
    else:
        text.append('当前数值由未舍入的已发表解释率与同口径分母换算，独立逐人复核及重测参照待服务器连接恢复。')
    text+=['','|方法|种子|72 人 REST2 MSE|72 人 REST1 MSE|217 人 MSE|','|---|---|---:|---:|---:|']
    def line(arm,seed,v):
        cols=[v[1],v[0],v[2]]
        text.append('|'+arm+'|'+seed+'|'+'|'.join('—' if x is None else f'{x:.9f}' for x in cols)+'|')
    for family,label in [('V4','真实 V4'),('random','随机归属'),('V0','无视角')]:
        vals=[]
        for s in (11,12,13):
            v=models[f'{family}_{s}'];vals.append(v);line(label,str(s),v)
        mean=[sum(c)/3 for c in zip(*vals)];line(label,'平均',mean)
    line('训练群体平均','固定',base);line('PCA k=64','固定',pca)
    text+=['',f'217 人面板中 PCA 覆盖 211 人、666 个视图；另 6 人来自 MS-A12、OWN-A24。已有 PCA 的子集上，PCA MSE 为 {eligible_pca:.9f}，群体平均 MSE 为 {eligible["baseline_MSE"]:.9f}，解释率为 {eligible["PCA_E"]:.4f}%。全 217 人分母与该子集单列。']
    if files:
        text+=['','在同一 211 人 PCA 子集上，三个种子平均 MSE 为 '+ '，'.join(f'{name} {sum(audit[f"{arm}_{s}"][3] for s in (11,12,13))/3:.9f}' for arm,name in [('V4','真实 V4'),('random','随机归属'),('V0','无视角')])+'。']
        avg=sum(Es[f'V4_{s}'][1] for s in (11,12,13))/3
        text+=['','## REST1 真值预测 REST2','',f'REST1→REST2 的 MSE 为 {retest["mse"]:.9f}；相对 REST2 群体均值的解释率为 {retest["E_pct"]:.6f}%。真实 V4 三种子平均解释率 {avg:.6f}%。']
        if retest['E_pct']>0:text.append(f'两者的解释率比为 {100*avg/retest["E_pct"]:.3f}%。')
        elif retest['E_pct']<0:text.append(f'解释率比的算术值为 {100*avg/retest["E_pct"]:.3f}%，分母为负，不能解读为达到上限的百分比。')
        else:text.append('重测解释率为零，比值未定义。')
        text+=['','该参照描述完整复现第一次扫描时的跨扫描误差；模型若削弱了只在第一次扫描出现的波动，可以超过这个参照。',f'两次扫描同人同图谱、FC 哈希和原冻结遮挡均已核对。遮挡 SHA-256 为 `{retest["mask_sha256"]}`。']
    text+=['','[任务 33 逐轮解释率](../main_table/epochs.tsv) · [72 人群体均值与 PCA](../../cross_scan_a/reconstruction.json) · [217 人全体及 PCA 子集分母](../../multiview_c5/screen/control.json)']
    (OUT/'README.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':render(sys.argv[1:])
