"""Write the task 16 section from cohort-level data only."""
from datetime import datetime, timedelta, timezone

TASKS=('asd','adhd','nyu','ucla')
METRIC_LABELS=('AUROC','ACC@0.5','平衡准确率','敏感度','特异度')
PAIR_LABELS=('ΔAUROC [95% CI]','ΔACC@0.5 [95% CI]','Δ平衡准确率 [95% CI]')
MEETING_GROUPS=('原始 Pearson','切空间','B','C3-half','C3ns-half')
MODES=((None,'全体'),('balanced','1:1'))



def time_text(epoch):
    return datetime.fromtimestamp(epoch,timezone(timedelta(hours=8))).strftime('%m-%d %H:%M')


def interval(point, bounds, digits=4):
    return f'{point:+.{digits}f} [{bounds[0]:+.{digits}f}, {bounds[1]:+.{digits}f}]'


def metric_cells(mu, sd=None, ci=None, indices=range(5)):
    cells = []
    for i in indices:
        f = '.4f' if i == 0 else '.2%'
        cell = format(mu[i], f)
        if sd is not None:
            cell += ' ± ' + format(sd[i], f)
        if ci is not None:
            lo, hi = ci[i]
            cell += f' [{lo:{f}}, {hi:{f}}]'
        cells.append(cell)
    return cells


def by_version(record):
    for key, label in MODES:
        if key is None:
            yield label, record
        elif key in record:
            yield label, record[key]


def grouped_table(data, task, table, groups, indices=range(5), missing=None, show_ci=True):
    rows = []
    for label in groups:
        record = data['means'].get(label, {}).get(task)
        if not record:
            note = missing(label, task) if missing else '在跑'
            rows.append([label, '全体 / 1:1', '—', *[note]*len(indices)])
            continue
        for version, values in by_version(record):
            cells = metric_cells(values['mean'], values['sd'], values.get('ci95') if show_ci else None, indices)
            rows.append([label, version, f"{record['k']}/{record['registered']}", *cells])
    return table(['配方 / 基线','人群口径','已出 / 登记',*[METRIC_LABELS[i] for i in indices]], rows)


def balanced_note(data, task):
    b = data['balanced'][task]
    return (f"全体 {b['original_n']} 人（{b['cases']} 病例 / {b['controls']} 对照），"
            f"1:1 每次 {b['n']} 人（每类 {b['n']//2} 人）。")


def render_overview(data, table):
    rows = []
    for group in MEETING_GROUPS:
        cells = []
        for t in TASKS:
            x = data['means'].get(group,{}).get(t)
            if not x:
                cells.append('在跑')
                continue
            flags = []
            for anchor, pair in x['paired'].items():
                for index, label in ((0,'AUC'),(2,'BA')):
                    if index >= len(pair['ci95']):
                        continue
                    lo, hi = pair['ci95'][index]
                    if lo > 0 or hi < 0:
                        relation = '+' if lo > 0 else '−'
                        flags.append(f'{label}{relation}{anchor}')
            flag = '、'.join(flags)
            cells.append(f"{x['mean'][0]:.4f} / {x['mean'][2]:.2%}（n={x['k']}）" + (f' {flag}' if flag else ''))
        rest = data['hcp_means'].get(group)
        rest_cell = '—'
        if rest:
            rest_cell = f"{rest['mean'][0]:.2f}%"
            if rest['sd'] is not None:
                rest_cell += f" ± {rest['sd'][0]:.2f} 点"
            rest_cell += f"（n={rest['k']}）"
        rows.append([group,*cells,rest_cell])
    return ('外部分类用全体人员，每格为 AUROC / 平衡准确率，n 为种子数，基线 n=1。'
            'AUC 或 BA 的符号标出相对 B11 或 Tangent 的同人配对 95% 区间全部在零以上（+）或以下（−）。'
            'B 行是三个种子的均值，B11 同时是该组三个种子之一与固定参照。标记按指标和外部集分别判定。'
            'HCP-Aging 单列 73 人 REST2 个体偏差解释率，外部结果用于报告泛化。'
            '\n\n'+table(['配方 / 基线',*[data['task_labels'][t][0] for t in TASKS],
                              'HCP-Aging 外部 REST2'],rows)
            +'\n\n[全体与 1:1 阈值指标](外部阈值指标.md) · [完整指标与配对区间](外部测试.md)')


def render_thresholds(data, table):
    sections = ['阈值固定为 0.5。全体和 1:1 共同使用原有预测。1:1 对多数类无放回下采样 2,000 次，'
                '少数类每次全保留。值为种子均值 ± 种子样本 SD，1:1 方括号为相同抽样人员下的 95% 抽样区间。'
                '两类人数相同，因此 1:1 的 ACC 与平衡准确率相等。ASD 本身 80/80，1:1 没有额外下采样变异。']
    for task in TASKS:
        if task in data.get('balanced',{}):
            sections.append(f"## {data['task_labels'][task][0]}\n\n{balanced_note(data, task)}\n\n"
                            +grouped_table(data,task,table,MEETING_GROUPS,range(1,5)))
    sections.append('[外部泛化总览](外部泛化总览.md) · [全部模型与逐种子结果](外部测试.md)')
    return '\n\n'.join(sections)


def render_development(data, table):
    labels = {'asd':'ASD（757 人）','adhd':'ADHD 站内（277 人）','ucla':'UCLA（171 人）'}
    sections = ['## 组会主表 · 五项分类指标',
                '同一批开发人员、同一外五折。AUROC 在折内按站点病例–对照对数加权，再取五折均值。'
                'ACC@0.5、平衡准确率、敏感度和特异度各自取外五折均值。'
                '同配方逐种子出分后计算均值 ± 种子样本 SD，两个基线各为一个确定性读出。'
                'ASD 按规则 (b) 优先 CC200，缺失回退 AAL116。ADHD 站内和 UCLA 用 Power264。'
                '原始 Pearson 使用任务单 14 对照，切空间沿用 TG0 的 Ledoit–Wolf 和折内参考点。']
    for task, label in labels.items():
        rows = []
        for group in data['groups']:
            row = data['means'].get(group,{}).get(task)
            if row:
                rows.append([group,f"{row['k']}/{row['registered']}",*metric_cells(row['mean'],row['sd'])])
        sections.append('### '+label+'\n\n'+table(['配方 / 基线','已出 / 登记',*METRIC_LABELS],rows))
    individual = [[tag, labels[task], *metric_cells(values)]
                  for tag, tasks in data['runs'].items() for task, values in tasks.items()]
    sections.append('<details>\n<summary>逐种子五项复核</summary>\n\n'
                    +table(['模型 / 种子','开发集',*METRIC_LABELS],individual)+'\n\n</details>')
    return '\n\n'.join(sections)


def render(data, table):
    cohorts=data['cohorts']
    labels={t:r[0] for t,r in data['task_labels'].items()}
    intro=('任务单 16 锁定的独立泛化评价。冻结 E20 编码器，按原生规则 (b) 读取。'
           '分类头按对应图谱使用全体可用开发人群，开发五折选 C，在开发侧重拟类别等权 L2 LR。阈值固定 0.5。'
           '外部集分数仅用于泛化报告。ADHD 按方案 A，从 PKU + KKI 277 人拟合后分别预测 OHSU + NI 及 NYU。'
           'COBRE 与 UCLA 共用 Power264、AAL116sphere，规则 (b) 固定 Power264。'
           'ASD 优先 CC200，无可用 CC200 时使用 AAL116。ABIDE-II、中日友好和 ADHD 方案 B 暂缓。'
           '北京时间 12-07 中午留一次快照，组会页随验收滚动更新。ASD 外部 AUROC 高于开发侧，原始 Pearson 也达到 0.797。'
           '这反映了 UM_1、YALE 与开发站点的差异，不能据此判断模型本身有所改善。'
           '\n\n[外部泛化总览](外部泛化总览.md) · [阈值指标全体与 1:1 对照](外部阈值指标.md)')
    site_rows=[]
    for t in (*TASKS,'hcp','asd-cc'):
        c=cohorts.get(t,{})
        for site,r in c.get('sites',{}).items():
            site_rows.append([labels[t],site,r['n'],r.get('cases','—'),r.get('controls','—'),
                              '/'.join(str(c['overlap'][k]) for k in ('pretraining_clean','pretraining','development','fixed_validation'))])
    sections=[intro,'## 人数与交集\n\n'+table(['外部集','站点','人数','病例','对照','交集 Clean / Clean+ABCD / 开发 / 固定验证'],site_rows)]
    state={'waiting':'待派发','running':'在跑','protected':'历史保护停，无 E20','failed':'评分失败','complete':'已完成','partial':'部分端点待补'}
    row_labels={'C2':'C2-s11','C3':'C3-s11','P0-C':'P0-C-s11','P1a05-C':'P1a05-C-s11','C2-s13':'C2-s13（偏离）'}
    waiting='在跑或待派发'
    def unavailable(tag,t):
        s=data['status'].get(tag,{})
        if s.get('state')=='partial':
            return s.get('pending',{}).get(t,'待核')
        if s.get('state')=='running':
            return '在跑'
        if tag.startswith('TG1-') and not s:
            return '在跑，待 E20'
        return state.get(s.get('state'),waiting)

    def group_unavailable(label, task):
        tags = data['groups'][label]
        return unavailable(tags[0], task) if len(tags) == 1 else waiting

    sections.append('## 主表 · 五项分类指标，全体与 1:1 并列\n\n'
                    '值为种子均值 ± 样本标准差（SD）。1:1 另给多数类下采样分布的 95% 区间。'
                    '同一外部集内，2,000 次无放回下采样在所有模型与种子共用，少数类每次全保留。'
                    '各次先按冻结的原预测和阈值出分，再取平均。ASD 80/80 已平衡，1:1 抽样区间因此退化为点值。'
                    'C2 保留全部四个种子，另列剔除已知偏离 s13 的敏感性汇总。')
    for task in TASKS:
        info = balanced_note(data, task)+'\n\n' if task in data.get('balanced',{}) else ''
        sections.append('### '+labels[task]+'\n\n'+info
                        +grouped_table(data,task,table,data['groups'],missing=group_unavailable))
    summary_diffs=[]
    for group,values in data['means'].items():
        for t in TASKS:
            for version, record in by_version(values.get(t,{})):
                for anchor,z in record.get('paired',{}).items():
                    intervals = [interval(d,c) for d,c in zip(z['delta'],z['ci95'])]
                    summary_diffs.append([group,labels[t],version,anchor,*intervals,*['—']*(3-len(intervals))])
    if summary_diffs:
        sections.append('## 主表同人配对差\n\n'
                        '全体用同一批人的 2,000 次有放回自助重抽。1:1 点估计取 2,000 次平衡下采样的平均差，'
                        '配对区间在每次平衡样本内按类别各有放回重抽一次，共 2,000 次。'
                        '同一轮内模型、种子和参照使用完全相同的人员索引。\n\n'
                        +table(['配方','外部集','人群口径','参照',*PAIR_LABELS],summary_diffs))
    sections.append('## 逐种子附表')
    for t in (*TASKS,'asd-cc'):
        if t=='asd-cc' and t not in cohorts:
            continue
        rows=[];paired_rows=[]
        for tag, results in data['runs'].items():
            r=results.get(t)
            if not r or 'metrics' not in r:
                continue
            for version, record in by_version(r):
                rows.append([row_labels.get(tag,tag),version,record['n'],
                             *metric_cells(record['metrics'],ci=record['ci95'])])
                for ref,z in record.get('paired',{}).items():
                    intervals = [interval(d,c) for d,c in zip(z['delta'],z['ci95'])]
                    paired_rows.append([row_labels.get(tag,tag),version,ref,*intervals,*['—']*(3-len(intervals))])
        heading='### '+labels[t]
        if t=='asd-cc':
            heading+='（次要终点，同人强制 CC200）'
        if rows:
            info = (balanced_note(data, t)+'\n\n') if t == 'asd-cc' and t in data.get('balanced', {}) else ''
            sections.append(heading+'\n\n'+info+table(['模型 / 种子','人群口径','N',*METRIC_LABELS],rows))
            if paired_rows:
                sections.append(table(['模型 / 种子','人群口径','参照',*PAIR_LABELS],paired_rows))
    hw=[]
    ledger=[]
    for group,tags in data['groups'].items():
        if group == data.get('sensitivity_group'):
            continue
        for tag in tags:
            st=data['status'].get(tag,{})
            if tag not in ('Pearson','Tangent'):
                r=data['hcp'].get(tag)
                if r:
                    lo,hi=r['ci95']
                    hw.append([row_labels.get(tag,tag),r['n'],f'{r["explained"]:.2f} [{lo:.2f}, {hi:.2f}]',
                               f'{r["mse"]:.6f}',f'{r["fixed_dev_mse"]:.6f}（{r["fixed_dev_space"]}）',
                               interval(r['paired_b11'][0],r['paired_b11'][1:],2) if 'paired_b11' in r else '—'])
            done=[labels[k] for k,v in data['runs'].get(tag,{}).items() if 'metrics' in v]
            if tag in data['hcp']:
                done.append('HCP-Aging')
            note=st.get('reason','')
            if st.get('state')=='partial':
                note='；'.join(labels[k]+' '+v for k,v in st.get('pending',{}).items())
            if st.get('state')=='running' and st.get('task') in labels:
                note='当前 '+labels[st['task']]
            eta=st.get('eta')
            if eta:
                note+='；预计 '+time_text(eta)
            ledger.append([group,row_labels.get(tag,tag),state.get(st.get('state'),'在跑，待 E20' if tag.startswith('TG1-') else waiting),
                           '、'.join(done) or '—',note or '—'])
    if hw:
        sections.append('## HCP-Aging 73 人跨扫描重建\n\n'+table(['模型/种子','人数','REST2 解释率 % [95% CI]',
                        '外部 REST2 固定遮挡 MSE','E20 训练侧固定验证 MSE','相对 B11（百分点）[95% CI]'],hw)
                        +'\n\n解释率分母为旧协议由训练人群估计的平均 FC，按相同外部人员与固定遮挡重新核对。切空间目标模型的外部 REST2 统一映回 Pearson。'
                        'J4 外部 REST2 用单图编码直连按双图合并表示训练的解码器，负解释率照实保留。'
                        'J4 的 E20 训练侧固定验证 MSE 来自原双图验证人员（83 人）。[J4 两种推断路径](J4.md)')
    rest_grouped=[]
    for label,r in data.get('hcp_means',{}).items():
        rest_grouped.append([label,f'{r["k"]}/{r["registered"]}',
                             *[f'{m:.4f} ± {s:.4f}' if s is not None else f'{m:.4f}'
                               for m,s in zip(r['mean'],r['sd'] or [None,None])]])
    if rest_grouped:
        sections.append('## 重建的种子汇总\n\n'+table(['配方','已出分种子','REST2 解释率（%）','外部 REST2 MSE'],rest_grouped))
    progress = data.get('cc200_supplement')
    supplement = ''
    if progress:
        n = f"{progress.get('matched',0)}/{progress.get('total',0)}"
        supplement = f"\n\n切空间强制 CC200 的补源核对：{progress['state']}，逐边通过 {n}。"
    sections.append('## 全登记与缺项\n\n'+table(['配方','模型','状态','已出分','排队或缺项说明'],ledger)
                    +'\n\n区间为同一人员索引下 2,000 次重抽样。相对 B11、切空间均使用同一批外部人员，参照出分后才填。'
                    '切空间沿用 TG0 判定可用的固定预训练参照。OHSU 多次扫描先核对 Fisher-z 合并可重现原始 FC，再平均各次 Ledoit–Wolf 协方差。单次扫描直接用 Ledoit–Wolf。无可复核实际时序的端点单独列缺项。'+supplement)
    return '\n\n'.join(sections)
