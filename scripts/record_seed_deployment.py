"""Render verified seed and natural-view results for the project handoff."""
import json
from pathlib import Path

def read(p):return json.loads(p.read_text())

def render(repo):
    directory=repo/'reports/seed_deployment'
    lines=['# 三次 HCP 初始化与 ABIDE 自然缺图谱比较','',
           '报告中的种子 1、2、3 对应实际随机数 11、23、37。同一人的所有视图共用原来的外折和内折。只有通过独立进程复算的项目才列入下表。[固定协议](../configs/abide_seed_deployment.json)','',
           '## 同一初始化从第 0 轮到第 10 轮','',
           'HCP 训练者 1,668 名、每人五套 FC，每轮更新 1,668 次。不同种子改变初始化、遮挡和训练次序；封存的 73 人不参加。每个检查点冻结，用 Glasser360 的 360×32 节点表示作按行展开，在原 436 人原五折内训练分类器。主指标为训练折内选 C 并校准后的五折平均 AUROC。历史固定 C=1 作次要参照。','',
           '| 组（实际种子） | 第 0 轮 | 第 10 轮 | 配对差 [条件95%区间] | C=1 第 0→10 轮 | 同站点内折均差 |',
           '|---|---:|---:|---|---|---:|']
    for i,seed in enumerate((11,23,37),1):
        p=directory/f'seed{seed}.json'
        if p.exists():
            z=read(p);m=z['metrics'];a,b=z['ci']
            lines.append(f"| {i}（{seed}） | {m['0']['nested']['AUROC']:.4f} | {m['10']['nested']['AUROC']:.4f} | {z['delta']:+.4f} [{a:+.4f}, {b:+.4f}] | {m['0']['fixed_C1']['AUROC']:.4f} → {m['10']['fixed_C1']['AUROC']:.4f} | {sum(z['within_site_fold_delta'])/5:+.4f} |")
    combined=directory/'combined.json'
    if combined.exists():
        r=read(combined);a,b=r['paired_subject_interval']
        lines+=['',f"三种子平均增量为 **{r['mean_AUROC_gain']:+.4f}**，配对区间 [{a:+.4f}, {b:+.4f}]；{r['positive_seeds']}/3 个种子点估计为正。区间在每个外折、诊断内重采样同一批人，同一人的三个种子共用抽样权重。它不估计跨新队列或任意随机种子的总体不确定性。"]
    lines+=['','## 每个人有几套图谱就用几套','',
            '每个外折中，每图谱分类器使用拥有该图谱的全部训练者。标准化、六档 C 选择和 Platt 校准只使用训练侧。五图谱可比较排名取外折训练中齐全者的内折折外 log loss；每个测试人只从实际可用图谱中取排名最佳的一套。融合复用各头的校准 logit 等权平均，不拟合额外温度。570 名持 2–4 套者为主评价，30 名单套者检查逐人恒等，436 名齐全者单列。原始 FC 与种子 1 第 10 轮冻结编码分别评估。','',
            '| 输入 | 组别（n） | 单套 log loss | 融合 log loss | 改善（单套减融合） |',
            '|---|---|---:|---:|---:|']
    notes=[]
    for m,label in [('raw','原始 FC'),('encoded','冻结编码')]:
        p=directory/f'deployment_{m}.json'
        if not p.exists():continue
        r=read(p)
        for name,z in [('2–4 套',r['partial'])]+[(f'{k} 套',v) for k,v in r['groups'].items()]:
            lines.append(f"| {label} | {name}（{z['n']}） | {z['single_loss']:.5f} | {z['fusion_loss']:.5f} | {z['gain']:+.5f} |")
        a,b=r['ci'];notes.append(f"{label}在 570 人上的配对 95% 区间为 [{a:+.5f}, {b:+.5f}]，单套 30 人全部逐人相等。")
    lines+=['',' '.join(notes),'','覆盖分母为既有来源并集 1,102 人。可用任一图谱覆盖 1,036 人，只用 Glasser 覆盖 504 人。570 人是观察性开发子集；各组合构成和来源有差异。436 齐全者在本表的单图谱参照和训练样本与以前固定 Glasser 的完全病例对照不同。','',
            '[聚合数值、各组合与复核文件](../reports/seed_deployment)']
    (repo/'docs/abide_seed_deployment.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__': render(Path.cwd())
