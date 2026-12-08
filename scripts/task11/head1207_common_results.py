"""Render the public-region classification heads from aggregate receipts."""
from head1207_results import TASKS, beijing_time


def render(public, table):
    r=public['progress']
    phase={'smoke':'CPU 跨轮短测','checking':'核对人员和公共区特征',
           'fitting':'拟合中','refitting':'外训练折重训中',
           'complete':'三病已验收','failed':'停止，待核服务器日志'}
    running=phase.get(r['state'],r['state'])
    if r.get('task'):
        running+=f" · {TASKS[r['task']][0]}"
    for field in ('head','atlas'):
        if r.get(field):
            running+=f" · {r[field]}"
    if r.get('fold'):
        running+=f" · 外折 {r['fold']}/5"
    inner=r.get('inner_fold') or r.get('inner')
    if inner:
        running+=f" · 内折 {inner}/3"
    counts=public['outer_fits_done']
    sections=[
        '## C1 · 公共 AAL116 分类头（规则 b）',
        '冻结 C3ns-s11-half E20。沿用已验收的填充版 AAL116 体积重叠映射，每人用登记图谱，'
        '和原生版使用同一批开发人员、外五折、内三折、选参与早停。H1、H2 使用 116×1,024 展平。'
        'H3 以同一份 116 区张量作逐区评分和 Top-K 池化。H1 复跑并与已验收的公共区概率和分数核对。'
        'H2 内折选 dropout 0.2／0.5，H3 内折选 K=16／32。每个内折最多 40 轮，'
        '连续 8 轮未改善即停，按选中配置的内折最佳轮数中位数在整个外训练折重拟。阈值固定 0.5。'
        '配对在相同外折、站点和诊断内重抽 2,000 次。所有评分限开发集。',
        f"**{running}。** H2 已保存 {counts['H2']}/20 个外折 × 图谱回执，H3 已保存 {counts['H3']}/20 个。",
    ]
    rows=[]
    for task,(label,n) in TASKS.items():
        for head in ('H1','H2','H3'):
            item=public['results'].get(task,{}).get(head)
            if not item:
                rows.append([label,n,head,'进行中' if r['state']!='failed' else '待核',*(['—']*7)])
                continue
            auc,acc,ba,sen,spe=item['metrics']
            pairs=['—','—']
            if head!='H1':
                a,b=item['delta']
                (al,ah),(bl,bh)=item['ci95']
                pairs=[f'{a:+.4f} [{al:+.4f}, {ah:+.4f}]',
                       f'{b*100:+.2f} [{bl*100:+.2f}, {bh*100:+.2f}]']
            rows.append([label,n,head,beijing_time(item['completed_at']),f'{acc:.2%}',f'{auc:.4f}',
                         f'{ba:.2%}',f'{sen:.2%}',f'{spe:.2%}',*pairs])
    sections.append(table(['任务','人数','分类头','完成（北京）','ACC@0.5','AUC','BA','SEN','SPE',
                           'ΔAUC [95% CI]','ΔACC 点 [95% CI]'],rows))
    sections.append('未平滑的训练和内验证损失、最佳轮和外折评分保存在 AutoDL '
                    '`runs/task9/head1207-common116/curves/`。H2、H3 的配对参照均为公共区 H1。')
    return '\n\n'.join(sections)
