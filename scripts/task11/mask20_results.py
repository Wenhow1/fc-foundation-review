"""Publish Task 20 results without reading any participant data."""
from datetime import datetime,timedelta,timezone

from external_results import METRIC_LABELS, metric_cells, interval

STATES={'completed':'已完成','running':'进行中（训练）','readout':'进行中（CPU 读出）',
        'queued':'未开始（CPU 短测已通过）','cpu':'进行中（CPU 短测）','failed':'已停止，待核'}
TZ=timezone(timedelta(hours=8))


def render(data,table):
    detail,classification,status=[],[],[]
    if data.get('reference'):
        base=data['reference']
        tag=data['baseline']
        reference=base['reconstruction']
        detail.append([tag,f"{reference['mse']:.6f}",'—',f"{reference['rest']:.2f}",'—','同种子参照'])
        n={'asd':757,'adhd':277,'ucla':171}
        for label,values in base['disease'].items():
            classification.append([tag,label,n[label],*metric_cells(values),'—'])
    for tag,record in data['models'].items():
        ready=record.get('result')
        error=record.get('error',{})
        eta=(datetime.fromtimestamp(record['eta'],TZ).strftime('%m-%d %H:%M') if record.get('eta')
             else '待估' if record['state']!='completed' else '—')
        base,rows=record['mask']
        status.append([tag, f'{base:.0%} / {rows:.0%}', STATES[record['state']],
                       record.get('epoch','—'),record.get('updates','—'),record.get('measured_mib','—'),
                       eta,error.get('mode',error.get('script','—'))])
        if not ready:
            continue
        q=ready['reconstruction']
        diff,*bounds=ready['rest_difference_pp']
        detail.append([tag,f"{q['mse']:.6f}",interval(ready['validation_mse_difference'],ready['validation_mse_ci95'],6),
                       f"{q['rest']:.2f}",interval(diff,bounds,2),ready['decision']])
        for disease,d in ready['disease'].items():
            classification.append([tag,disease,d['n'],*metric_cells(d['values']),interval(d['delta'],d['ci'])])
    sections=['任务单 20。C3ns-s11-half 同配方参照，单种子 s11、结果初步。'
              '层数、宽度、训练名单、固定 191 人验证、边遮挡 50% 和重建目标沿用现行登记。'
              '表中运行时间为北京时间。外部测试无本任务票据。']
    sections.append(table(['作业','节点遮挡 / 整行额外遮挡','状态','当前轮','累计步','实测峰值 MiB',
                           '预计 E20','停止阶段'],status))
    if detail:
        sections.append(table(['作业','191 人 MSE','ΔMSE [95% CI]','72 人 REST2 %',
                               'ΔREST2（点）[95% CI]','登记判读'],detail))
        sections.append(table(['作业','开发任务','人数',*METRIC_LABELS,'ΔAUROC [95% CI]'],classification))
    sections.append('NM0 以 ASD 或 UCLA 的同人 AUROC 区间完全低于零为维持 20% 的条件。'
                    'P1b10 须满足 REST2 差 ≥ −1 个百分点且三病区间上界均 ≥ 0。NM30 只提供比例点。'
                    'TG1 s12 等任务单 15 门槛满足和文皓确认。')
    return '\n\n'.join(sections)
