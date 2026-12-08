"""Render aggregate-only CPU classification-head results in the meeting package."""
from collections import Counter
from datetime import datetime, timedelta, timezone

TASKS = {'asd': ('ASD',757),'adhd': ('ADHD 站内',277),'ucla': ('UCLA',171)}
METRICS = ('AUROC','ACC@0.5','平衡准确率','敏感度','特异度')
PHASES = {'waiting_features':'正在提取冻结特征','profiling':'正在实测全宽输入',
          'fitting':'正在内三折训练','refitting':'正在重训外训练折',
          'complete':'三病已验收','failed':'进程停止，待核日志'}


def beijing_time(stamp):
    if not stamp:
        return '—'
    return datetime.fromtimestamp(stamp, timezone(timedelta(hours=8))).strftime('%m-%d %H:%M:%S')


def render(data, table, existing_h1):
    live = data['progress']
    results = data['outputs']
    profile = live.get('profile', {})
    phase = PHASES[live['state']]
    if live['state'] in ('fitting','refitting'):
        task = TASKS[live['task']][0]
        phase += f"，{task} · {live['atlas']} · 外折 {live['fold']}/5"
        if live['state']=='fitting':
            phase += f"，内折 {live['inner_fold']}/3，dropout {live['dropout']:g}"
    f = live.get('features',{})
    if f.get('task'):
        phase += f"，{TASKS[f['task']][0]} · {f['atlas']} {f['done']}/{f['total']}"
    sections = [
        '冻结 C3ns-s11-half 的 E20（预训练一层、种子 11、无跨图谱对比）。'
        '沿用主表原生读出和规则 b。ASD 优先 CC200，缺该图谱用 AAL116；ADHD 与 UCLA 用 Power264。'
        '外五折人员、标签、折号和 ADHD 站点与现行 H1 一致。只用开发集。',
        'H1 为类别等权 L2 逻辑回归。H2 为 Linear(D→64) → LayerNorm → ReLU → Dropout(p) → Linear(64→1)。'
        'AdamW 学习率 0.001、权重衰减 0.01、batch 64。每个外训练折内用三折的平均最小类别等权验证 BCE'
        '选择 p=0.2 或 0.5。每个内折最多 40 轮、连续 8 轮未改善即停；'
        '用选中 p 的内折最佳轮数中位数，在整个外训练折重训后评分。外折只在训练结束时计算一次。',
        f"**{phase}。** 已保存外折 × 图谱读出 {live['outer_fits_done']}/20。",
    ]
    if profile:
        mode = ('使用全宽原生节点展开，复用主表 H1。' if profile['mode']=='full' else
                '采用分脑区 PCA64。内折和外折分别只用各自训练人群拟合 PCA，H1、H2 使用同一投影。'
                '另保留全宽 H1 指标用于对照。')
        cost = (f" ASD CC200 试跑每轮约 {profile['seconds_per_epoch']:.2f} 秒，"
                f"进程 RSS 峰值 {profile['peak_rss_mib']:.0f} MiB。"
                if 'seconds_per_epoch' in profile else '')
        sections.append(mode+cost)
    rows=[]
    paired=[]
    selections=[]
    for t,(name,n) in TASKS.items():
        item = results.get(t)
        if not item:
            if t in existing_h1:
                auc, acc, *rates = existing_h1[t]
                rows.append([name,n,'H1 · 既有全宽',f'{acc:.2%}',f'{auc:.4f}',*(f'{v:.2%}' for v in rates)])
            rows.append([name,n,'进行中' if live['state']!='failed' else '待核',*(['—']*5)])
            continue
        labels={'h1':'H1' if item['profile']['mode']=='full' else 'H1 · PCA64',
                'h2':'H2' if item['profile']['mode']=='full' else 'H2 · PCA64',
                'h1_native':'H1 · 全宽参照'}
        for key,values in item['metrics'].items():
            first=[f'{values[1]:.2%}',f'{values[0]:.4f}',*(f'{v:.2%}' for v in values[2:])]
            rows.append([name,n,labels[key],*first])
        a,b = item['delta']
        ai,bi = item['ci95']
        paired.append([name,f'{a:+.4f} [{ai[0]:+.4f}, {ai[1]:+.4f}]',
                      f'{100*b:+.2f} [{100*bi[0]:+.2f}, {100*bi[1]:+.2f}]',
                      beijing_time(data.get('completed_at',{}).get(t))])
        chosen = Counter(f"{x['dropout']:g}" for x in item['choices'])
        epochs = [x['epochs'] for x in item['choices']]
        selections.append([name,chosen.get('0.2',0),chosen.get('0.5',0),
                           f'{min(epochs)}–{max(epochs)}',item['curve_rows']])
    sections.append(table(['任务','人数','分类头或状态',METRICS[1],METRICS[0],*METRICS[2:]],rows))
    if paired:
        sections.append('同人配对按外折、站点和诊断分层自助重抽 2,000 次。'
                        'ADHD 的 AUROC 为站内 AUROC 按病例–对照对数加权，再对五折等权。')
        sections.append(table(['任务','ΔAUROC [95% CI]','ΔACC@0.5（百分点）[95% CI]',
                               'H2 完成（北京）'],paired))
        sections.append(table(['任务','选 p=0.2 的折 × 图谱','选 p=0.5 的折 × 图谱','重训轮数','损失明细行数'],selections))
    sections.append('每任务的 H2 未平滑训练／内验证曲线保存在 AutoDL '
                    '`runs/task9/head1207/curves/{asd,adhd,ucla}-mlp.csv` 和对应 PNG。'
                    '外折重训仅记录训练曲线及一次外折评分。既有 H1 的内折／外折拟合终点损失保存在同目录的 '
                    '`*-h1-endpoints.json`。拟合中的曲线按图谱、外折和内折写入 '
                    '`runs/task9/head1207/private/fits/`。')
    if live.get('error'):
        sections.append(f"进程错误类型为 `{live['error']}`。详情见 AutoDL `runs/task9/head1207/fit.log`。")
    return '\n\n'.join(sections)
