"""Assemble the ABCD page in the order fixed by Task 19."""
from datetime import datetime, timedelta, timezone


def render(agg, previous, acquisition, table):
    x=agg.get('task19',{})
    r=x.get('distribution',{})
    sections=['# ABCD · 训练预算和数据来源排查',
              '### FC 分布',
              '当前设计期 Clean 3,717 人，扩展后 12,809 人，含 ABCD 9,092 人。'
              'ABCD 使用原 Shen268 文件顺序，保留全脑均值。以下各库统计限各自登记训练人员。']
    if r:
        def cell(q,d=4):
            return f'{q[1]:.{d}f} [{q[0]:.{d}f}, {q[2]:.{d}f}]'
        rows=[]
        for g in r['groups']:
            rows.append([g['dataset'],g['atlas'],g['n'],cell(g['whole_r']),cell(g['edge_sd']),
                         cell(g['median_row_r']),cell(g['low_rows'],1),f'{g["any_low"]/g["n"]:.1%}'])
        sections.append(table(['库','图谱','训练人数','全脑平均 r','非对角 SD','个人行均值中位数','低均值行数','≥1 标记行'],rows))
        sections.append('各连续量以中位数 [第 25、75 百分位] 报告。低均值行采用库内统一的逐人稳健 z < −3，常数行另计。'
                        '此前 Yale 的 165/410 含固定验证者，本表同规则训练侧为 157/389。'
                        '两个 Shen268 值域差异同时包含人群、采集及去噪差异。ABCD 提供方的 GSR 口径仍未知。')
    else:
        sections.append('训练 FC 分布正在按库统计。')
    sections.append(acquisition.strip())
    sections.append('## 旧配方观测')
    rows=[]
    for tag in ('C2','J5-B','J5-eq','J5-temp'):
        fresh=agg.get(tag,{})
        row=previous['eval'].get(tag,{})
        value=fresh.get('reconstruction',row.get('reconstruction',{}))
        disease=fresh.get('tasks',row)
        if value:
            rows.append([tag,'作废，E10 偏离' if tag=='J5-eq' else '旧配方已验收',
                         format(value['rest'],'.2f'),format(value['mse'],'.6f'),
                         *[format(disease[t]['auc'],'.4f') if t in disease else '—' for t in ('asd','adhd','ucla')]])
    sections.append(table(['模型','状态','72 人 REST2 %','固定 MSE','ASD AUROC','ADHD AUROC','UCLA AUROC'],rows))
    sections.append('旧 J5-B 相对 C2 的 REST2 提高 +5.79 点 [2.78, 9.21]，ASD 和 UCLA 的 AUROC 分别下降 0.0334、0.1366，区间均低于零。'
                    'J5-temp 的 REST2 差 +1.47 点，区间跨零，ASD、UCLA 仍下降。旧 J5-eq 第 10 轮偏离，作废。')
    fixed=x.get('fixed',{}).get('models',{})
    if fixed:
        order=('C2','J5-B','J5-temp')
        rows=[[ds,v['n'],*[f"{fixed[t][ds]['mse']:.6f}" for t in order]] for ds,v in fixed['C2'].items()]
        sections.append('### 固定验证分库 MSE\n\n'+table(['库','人数',*order],rows)+
                        '\n\n只读固定 191 人。先对每人可用图谱平均，再在库内按人平均。COBRE 是外部测试，固定验证没有 COBRE。')
    cka=x.get('cka',{}).get('atlas',{})
    if cka:
        sections.append('### UCLA 节点表示\n\n'+table(['图谱','人数','C2 与 J5-B 线性 CKA'],
                         [[k,v['n'],f'{v["cka"]:.4f}'] for k,v in cka.items()])+
                         '\n\n每个人按原生图谱行序展开冻结节点后跨人计算 CKA。')
    sections.append('## 三个候选原因和 2×2\n\n'
                    '训练预算用同人群的短训与长训区分。ABCD 的人群及处理来源用同预算两格区分。'
                    'FC 数值特征的描述检查只提供候选解释。四格都保留 C3ns-half 的一层、无 SimSiam、每人 5e−5。\n\n'
                    'ASD 或 UCLA 的同人 ΔAUROC 区间整体低于零判为明显下降。Clean 长训也下降且接近扩展长训，支持预算解释。'
                    '扩展等预算下降而 Clean 长训不下降，支持扩展人群或来源解释。仅扩展长训下降时讨论交互。'
                    '扩展等预算未见明显下降且 REST2 提高时，作为候选。按库去全局均值只登记，等老师意见。')
    sections.append('## 新配方作业')
    rows=[['C3ns-s11-half','3,717 / 4,660','已有 E20','—','29.94%','三项配对参照']]
    tz=timezone(timedelta(hours=8))
    for tag,a in x.get('arms',{}).items():
        spec=a['spec']
        eta='—'
        if a.get('eta'):
            eta=datetime.fromtimestamp(a['eta'],tz).strftime('%m-%d %H:%M')
        elif a['state'] in ('待 CPU 跨轮','候排','在跑'):
            eta='待实测估时'
        recon=a.get('reconstruction')
        pair=a.get('paired',{})
        rows.append([tag,f'{spec["people"]:,} / {spec["total"]:,}',a['state']+
                     (' · 单种子、初步' if recon else ''),eta,f"{recon['rest']:.2f}%" if recon else '—',
                     ' / '.join(f"{pair[t]['delta'][0]:+.4f} [{pair[t]['ci'][0][0]:+.4f}, {pair[t]['ci'][0][1]:+.4f}]"
                         for t in ('asd','adhd','ucla')) if pair else '—'])
        if a.get('by_dataset'):
            sections.append('### '+tag+' 固定验证 MSE\n\n'+table(['训练外固定验证库','人数','MSE','Δ vs C3ns-s11-half'],
                             [[ds,z['n'],f'{z["mse"]:.6f}',f'{z["delta_vs_base"]:+.6f}'] for ds,z in a['by_dataset'].items()]))
    sections.append(table(['模型','人数 / 更新','状态','E20 预计北京时间','REST2','ΔASD / ADHD / UCLA AUROC [95% CI]'],rows))
    return '\n\n'.join(sections)+'\n'
