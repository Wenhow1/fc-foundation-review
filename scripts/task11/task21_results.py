"""Render live Task 21 aggregate results without copying participant records."""
from datetime import datetime, timedelta, timezone

from head1207_results import TASKS, beijing_time, render as render_h2

BEIJING = timezone(timedelta(hours=8))
GPU_PHASE = {'cpu_gate':'进行中（CPU 跨轮）','gpu_gate':'进行中（显存准入）',
             'training':'进行中（训练）','readout':'进行中（读出）',
             'complete':'已验收','failed':'停止，待核'}
CPU_PHASE = {'waiting_features':'进行中（等待冻结特征）','fitting':'进行中',
             'complete':'已验收','failed':'停止，待核'}


def eta(t):
    return datetime.fromtimestamp(t,BEIJING).strftime('%m-%d %H:%M') if t else '首个完整轮或折后更新'


def metrics(x):
    return [f'{x[1]:.2%}',f'{x[0]:.4f}',*(f'{v:.2%}' for v in x[2:])]


def diff(d, ci, digits=4, scale=1):
    return f'{d*scale:+.{digits}f} [{ci[0]*scale:+.{digits}f}, {ci[1]*scale:+.{digits}f}]'


def render(data, head, development, table, figures, terminal_steps):
    sections = ['任务单 21，单种子初步。G1–G3 以 C3ns-s11-half 为同人配对参照，'
                'G4 从头监督。所有分类只用登记的开发外五折。']
    rows=[]
    reconstruction=[]
    outcomes=[]
    supervised=[]
    for tag, row in data['gpu'].items():
        p=row['progress']
        updates = terminal_steps.get(tag, p.get('updates', '—'))
        detail=(f"{row['folds_done']}/10 外折" if 'folds_done' in row else
                f"E{row.get('saved',0)}/20，步数 {updates}")
        rows.append([tag,GPU_PHASE[row['state']],detail,row['peak_mib'] or '—',
                     row.get('reserved_mib') or '—',
                     eta(row.get('eta')) if row['state']=='training' else '—',
                     beijing_time(row.get('training_completed_at')),
                     beijing_time(row.get('readout_completed_at'))])
        r=row['result']
        if 'reconstruction' in r:
            a,b=r['reconstruction']
            decision=r['decision']
            if isinstance(decision,dict):
                decision='；'.join(k+' '+v for k,v in decision.items())
            reconstruction.append([tag,f"{a['mse']:.6f}",f"{a['rest']:.2f}%",f"{b['rest']:.2f}%",
                                   diff(r['rest_difference_pp'][0],r['rest_difference_pp'][1:],2),decision])
            for key,m in r['disease'].items():
                outcomes.append([tag,TASKS[key][0],*metrics(m['s12']),
                                 diff(m['delta'][0],m['ci95'][0]),diff(m['delta'][1],m['ci95'][1],2,100)])
        elif tag=='E4-sup':
            for key,m in r.items():
                supervised.append([tag,TASKS[key][0],*metrics(m['metrics']),
                                   diff(m['delta'][0],m['ci95'][0]),diff(m['delta'][1],m['ci95'][1],2,100),
                                   beijing_time(row.get('cohorts_completed_at',{}).get(key))])
    sections.append('## G1–G4 训练和读出')
    sections.append(table(['作业','状态','进度','实测峰值 MiB','当前登记 MiB','预计完训（北京）',
                           '实际完训（北京）','G1–G3 读出完成（北京）'],rows))
    sections.append('G1 为轮廓和网络同时遮 50%；G2 为旧轮廓和值／可见标记两段；'
                    'G3 去掉坐标支路 GELU。G4 补 ADHD 277、UCLA 171；既有 ASD E4 报告为 '
                    '757 人、AUROC 0.5629、ACC 51.65%，其区间参照是 B11。'
                    'G4 逐轮损失保存于各外折的 `metrics.json`；早停用 logits 上计算的交叉熵。'
                    '阈值分类与 AUROC 用保序的分数，概率和 logit 保存在服务器。')
    if reconstruction:
        sections.append(table(['作业','固定 191 人 MSE','72 人 REST2','C3ns-s11-half REST2','ΔREST2 点 [95% CI]','登记判读'],reconstruction))
    outcomes_header=['作业','任务','ACC','AUC','BA','SEN','SPE','ΔAUC [95% CI]','ΔACC 点 [95% CI]']
    if outcomes:
        sections.append(table(outcomes_header,outcomes))
    if supervised:
        sections.append(table([*outcomes_header,'G4 结果完成（北京）'],supervised))
    if head:
        sections.append('## C1 · H1 / H2 / H3')
        sections.append(render_h2(head,table,development.get('runs',{}).get('C3ns-s11-half',{})))
        sample=head['progress'].get('profile',{})
        if 'upper_hours' in sample and len(head['outputs'])<3:
            sections.append(f"按 ASD CC200 试跑及最大轮数外推，H2 三病训练约需 {sample['upper_hours']:.1f} 小时。"
                            '估时以实跑各折更新。')
    rows=[]
    region=[]
    for lane,item in data['cpu'].items():
        p=item['status']
        name={'H3':'C1 · H3 Top-K','C2':'C2 · 读出方式','C3':'C3 · 脑区贡献与梯度'}[lane]
        target=p.get('task','')
        sections.append(f"**{name}**　{CPU_PHASE.get(p.get('state'),'进行中')}，"
                        f"{len(item['results'])}/3 个任务归档"
                        +(f"，当前 {TASKS[target][0]}" if target else '')
                        +(f"，预计 {eta(item['eta'])}" if item.get('eta') else
                          '，首个完整任务后估时' if p.get('state')=='fitting' else '')+'。')
        for t,r in item['results'].items():
            if lane=='C3':
                region.append([TASKS[t][0],r['atlas'],r['n'],', '.join(map(str,r['top10'])),
                               ', '.join(map(str,r['gradient_top10'])),f"{r['mean_jaccard']:.3f}"])
                continue
            modes={'H3':r} if lane=='H3' else r
            for method,m in modes.items():
                label={'aal116':'公共 AAL116 展平','mean':'全脑平均','H3':'H3 · Top-K'}[method]
                rows.append([TASKS[t][0],label,*metrics(m['metrics']),
                             diff(m['delta'][0],m['ci95'][0]),diff(m['delta'][1],m['ci95'][1],2,100)])
    sections.append('H3 使用 12-02 的共享评分和加权隐藏池，K=16/32 在内折选择；'
                    '每任务损失和最佳轮留在 AutoDL `task21/H3-fits/` 与 `head1207/curves/`。'
                    'C2 保留规则 b 并用同一个 L2 LR 协议，原生参照为 C1 的现行 H1。')
    if rows:
        sections.append(table(['任务','做法','ACC','AUC','BA','SEN','SPE','ΔAUC [95% CI]','ΔACC 点 [95% CI]'],rows))
    h3=data['cpu']['H3']['results']
    if h3:
        sections.append(table(['H3 任务','选 K=16 的折 × 图谱','选 K=32 的折 × 图谱','损失明细行数'],
                              [[TASKS[t][0],r['k']['16'],r['k']['32'],r['curve_rows']] for t,r in h3.items()]))
    h2=head.get('outputs',{})
    sds=development.get('means',{}).get('C3ns-half',{})
    if len(h3)==len(h2)==3 and len(sds)==3:
        selections=[]
        for label, results in [('H2',h2),('H3',h3)]:
            wins=[TASKS[t][0] for t,m in results.items() if m['delta'][0]>sds[t]['sd'][0]]
            selections.append([label,'、'.join(wins) or '无',len(wins),'考虑替换' if len(wins)>=2 else '维持 LR'])
        sections.append('C1 以当前 C3ns-half 各开发任务的种子 AUROC SD 作为登记门槛。')
        sections.append(table(['分类头','超过一倍 SD 的任务','任务数','登记判读'],selections))
    if region:
        sections.append(table(['任务','原生图谱','人数','贡献前十 ROI','梯度前十 ROI','十折对 Jaccard 均值'],region))
        sections.append('按外训练折所选的 C 拟合线性头。贡献为逐人中心化表示与系数乘积按区求和后取绝对值，'
                        '梯度为分类 logit 对节点表示的 L2 范数。这里的脑区分数是模型解释，不能作因果解释。')
        sections.extend(f'![{TASKS[t][0]} 区域贡献与梯度](Task21-C3-{t}.png)' for t in figures)
    return '\n\n'.join(sections)
