"""Publish the development-only ASD complementarity result when complete before freeze."""


def render(data,table):
    if not data:
        return ''
    rows=[]
    for atlas,v in data['coverage'].items():
        frame_counts={int(k):n for k,n in v['frames'].items()}
        n=v['n']
        frame_range=f'{min(frame_counts)}–{max(frame_counts)}' if frame_counts else '—'
        rows.append([atlas,n,v['regions'],frame_range,f'{v["n_ge_t"]}/{n}' if n else '—'])
    text=['## 任务单 18 · ASD 原始 FC 多图谱互补性（初步）',
          '开发 757 人，B11 外五折。主比较使用所有可用图谱同时通过来源核验和时序质控的人。',
          table(['图谱','可用人数','节点 N','时间点 T','N ≥ T'],rows)]
    if not data['main']:
        text.append('全图谱交集的五折类别覆盖不足，主判据待定。')
    for name,m in data['main'].items():
        text.append(f'### {name} · 同人完整图谱 {m["n"]} 人')
        text.append('现有 S1 表的历史双图结果为 718 人中 150 人全错、164 人部分错。以下双图来自本单同折同人原始特征对照。')
        text.append(table(['图谱组合','全对','全错','部分错'],[
            ['AAL116 + CC200',m['two_wrong_counts'][0],m['two_wrong_counts'][-1],m['two_partial']],
            ['全部图谱',m['wrong_counts'][0],m['wrong_counts'][-1],m['partial']]
        ]))
        text.append(table(['错图数量','人数'],[[i,n] for i,n in enumerate(m['wrong_counts'])]))
        points=[]
        for tag,r in m['scores'].items():
            d=r['delta']['auc'];ci=r['delta_ci95']['auc']
            scores=r['metrics']
            points.append([tag,*[f'{scores[k]:.4f}' for k in ('auc','acc','balanced_acc')],
                           f'{d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]'])
        text.append(table(['读出','AUROC','ACC@0.5','平衡准确率','ΔAUC 对内三折择优 [95% CI]'],points))
        text.append(table(['图谱对','错误 κ','分数相关 r'],[
            [a,*[f'{r[k]:.4f}' if r[k] is not None else '无定义' for k in ('kappa','score_r')]]
            for a,r in m['pairwise'].items()
        ]))
        comparison='、'.join(m['qualifying_combinations']) or '无'
        text.append(f'部分错比例差 {m["partial_delta_pp"]:+.2f} 点。达到增益门槛的组合为 {comparison}。'
                    f'本次单图 AUC 最高的是 {m["highest_observed_single"]}。')
    rows=[]
    for atlas,results in data['available'].items():
        if 'unavailable' in results:
            rows.append([atlas,'外折类别不足','—','—','—','—'])
            continue
        for name,r in results.items():
            rows.append([atlas,name,r['n'],*[f'{r["metrics"][k]:.4f}' for k in ('auc','acc','balanced_acc')]])
    text.append('### 各图谱可用人员补充表\n\n'+table(['图谱','特征','人数','AUROC','ACC','平衡准确率'],rows))
    decision=(
        '至少一种特征的同人部分错比例增量达到 10 点，且概率平均或堆叠的 ΔAUROC ≥ 0.01、区间下界大于零。'
        if data['supports_more_atlases'] else
        '当前结果未同时满足部分错比例增量和组合 AUC 增益两条门槛。'
    )
    if data['main']:
        text.append(decision)
    return '\n\n'.join(text)
