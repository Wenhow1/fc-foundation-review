"""Aggregate-only tables for the standard AAL116 baseline."""
import csv

LABELS = {
    ('dev','asd'):'ASD', ('dev','adhd'):'ADHD 站内', ('dev','ucla'):'UCLA',
    ('external','asd'):'ASD UM_1 + YALE', ('external','adhd'):'ADHD OHSU + NI',
    ('external','nyu'):'ADHD NYU', ('external','ucla'):'COBRE',
}
READOUT = {'Pearson':'原始 FC + L2 LR','Tangent':'切空间 + L2 LR'}
VERSION = {'dev':'开发五折','original':'外部原比例','balanced':'外部 1:1'}
METRICS = ('acc','auc','ba','sen','spe')
INDICES = (1,0,2,3,4)


def render(data, table, directory, external_counts):
    p = data['state']
    coverage=[]
    rows=[]
    metrics=[]
    for (scope,task),label in LABELS.items():
        endpoint=f'{scope}-{task}'
        cov=data['coverage'][endpoint]
        n=cov['n']
        coverage.append([label,'开发' if scope=='dev' else '外部',n,cov['aal116'],cov['aal116sphere'],
                         {'ready':'已有标准 AAL116','missing_standard_aal116':'标准 AAL116 同源输入待补',
                          'awaiting_athena':'学校 Athena 同源提取中',
                          'missing_development_roster':'开发侧完整同源名单待补'}
                         .get(cov['state'],cov['state'])])
        modes=('dev',) if scope=='dev' else ('original','balanced')
        for method,title in READOUT.items():
            result=data['results'].get(f'{endpoint}-{method}',{}).get('result',{})
            for mode in modes:
                r=result.get(mode)
                display_n=external_counts.get(task,{}).get('n') if mode=='balanced' else n
                pending={'awaiting_athena':'进行中（学校 CPU 提取）',
                         'missing_standard_aal116':'缺标准 AAL116 同源输入',
                         'missing_development_roster':'待完整开发名单'}
                phase='已验收' if r else pending.get(cov['state'],
                                                    '待核服务器回执' if p['state']=='failed' else '进行中')
                values=r['metrics'] if r else [None]*5
                native=r['native'] if r else [None]*5
                delta=r['delta'] if r else [None]*5
                rec=dict(scope=scope,task=task,cohort=label,method=method,version=mode,n=display_n,status=phase)
                for i,key in zip(INDICES,METRICS):
                    rec.update({key:values[i],f'{key}_native':native[i],f'delta_{key}':delta[i]})
                metrics.append(rec)
                result_cells=['—']*5
                if r:
                    result_cells=[]
                    for i in INDICES:
                        value=values[i]
                        change=delta[i]
                        result_cells.append(f'{value:.4f} ({change:+.4f})' if i==0 else
                                            f'{value:.2%} ({100*change:+.2f} 点)')
                rows.append([label,VERSION[mode],display_n or '—',title,*result_cells,phase])
    fields=['scope','task','cohort','method','version','n','status',*METRICS,
            *(f'{x}_native' for x in METRICS),*(f'delta_{x}' for x in METRICS)]
    with (directory/'AAL116基线.csv').open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(metrics)
    note = ('标准 AAL116 指 116 个解剖标签区域的均值时序。材料中登记的 AAL116sphere 使用球形采样，'
            '本表保持标准 AAL116 口径。人员不足时保留原分组人数，分数留空。')
    audit_rows=[]
    for endpoint, audit in data.get('sources',{}).items():
        scope,task=endpoint.split('-',1)
        field='max_abs_power_pearson_replay_error' if task in ('adhd','nyu') else 'max_abs_pearson_error'
        count=audit['time_series']
        audit_rows.append([LABELS[scope,task], '开发' if scope=='dev' else '外部',
                           f"{count}/{audit['n']}", 'Power264' if task in ('adhd','nyu') else 'AAL116',
                           f'{audit[field]:.2e}' if count else '—'])
    source_audit = table(['任务','数据范围','通过同源回放人数','回放图谱','通过样本最大逐边绝对误差'],
                         audit_rows) if audit_rows else None
    sections = [
        note,
        'ASD 使用 PCP C-PAC 的 filt_noglobal 时序，开发 757 人和外部 160 人均通过与登记 FC 的逐边回放。'
        '学校 Athena 预处理 BOLD 可按文件名对上 ADHD 开发 277 人、OHSU+NI 127 人与 NYU 216 人，'
        '提取后再逐人回放现行 Power264，核对同一扫描。UCLA 和 COBRE 的登记时序是 AAL116sphere，'
        '历史重提只覆盖少量可配对扫描，目前未定位到两份完整名单的同流程标准 AAL116 时序。'
        '[ABIDE PCP 来源](https://preprocessed-connectomes-project.org/abide/download.html) · '
        '[ADHD-200 Athena 来源](https://preprocessed-connectomes-project.org/adhd200/) · '
        '[UCLA 与 COBRE 历史采样核查](../../../../reports/task15_sampling/README.md)',
        '开发侧复用既有外五折，内三折选 C。原始 FC 为 Pearson 非对角上三角，'
        '切空间先用 Ledoit–Wolf 收缩，参照在每个训练折内估计。外部侧复用任务单 16，'
        '只用全开发人群拟合，C 在开发五折选定。外部切空间沿用预训练 Clean 的固定 AAL116 参照。'
        '类别等权 L2 LR，阈值 0.5。1:1 与现行外部表共用 2,000 次多数类无放回下采样。'
        '外部结果只报告泛化。',
        '数值括号内为 **标准 AAL116 减现行原生图谱基线**，AUC 差用 AUC 单位，其余用百分点。'
        '[汇总 CSV](AAL116基线.csv) · [原开发主表](M1.md) · [原外部主表](外部测试.md)',
        '## 输入核对\n\n'+table(['任务','数据范围','原名单人数','标准 AAL116 已登记','AAL116sphere 已登记',
                                 '状态'],coverage),
    ]
    if p.get('host') == 'school':
        sections.append('ADHD 三组使用学校侧与登记 Power264 对应文件 SHA-256 相同的副本校验，'
                        '并在学校 CPU 使用 scikit-learn 1.7.2 拟合。个体时序、特征和概率保留在学校服务器。')
    if source_audit:
        sections.append(source_audit)
    sections.append('## 五项结果与差值\n\n'+table(
        ['任务','口径','人数','基线','ACC@0.5','AUC','BA','SEN','SPE','状态'],rows))
    return '\n\n'.join(sections).strip()
