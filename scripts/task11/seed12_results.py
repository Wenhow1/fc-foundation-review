"""Render the December 7 seed replications in the rolling meeting results."""
from datetime import datetime, timedelta, timezone

from head1207_results import beijing_time

BEIJING = timezone(timedelta(hours=8))
STATES = {'cpu_gate': '进行中（CPU 跨轮）', 'gpu_gate': '进行中（显存准入）',
          'training': '进行中（训练）', 'readout': '进行中（CPU 读出）',
          'accepted': '读出已验收', 'failed': '停止，待核'}
METRICS = ('AUROC', 'ACC@0.5', '平衡准确率', '敏感度', '特异度')
DIRECTIONS = {'same_forward':'同图正向','same_reverse':'同图反向',
              'cross_forward':'跨图正向','cross_reverse':'跨图反向'}


def render(runs, table, terminal_steps):
    rows = []
    for tag, item in runs.items():
        eta = datetime.fromtimestamp(item['eta'], BEIJING).strftime('%m-%d %H:%M') if item.get('eta') else '—'
        updates = terminal_steps.get(tag, item.get('updates')) or '—'
        rows.append([tag, item['reference'], STATES[item['state']], f"E{item['saved']}/20",
                     item.get('current_epoch') or '—', updates,
                     item['peak_mib'] or '—', item.get('reserved_mib') or '—', eta,
                     beijing_time(item.get('training_completed_at')),
                     beijing_time(item.get('readout_completed_at'))])
    sections = [
        '12 月 7 日登记两项种子 12 复验。长训采用原 Clean 3,717 人、16,020 步、一层、去 SimSiam、每人 5e−5。'
        '认人组沿用任务单 17 的 λ=0.001、温度 0.1、4,096 队列和同站点难负例设置。'
        '两组沿用固定 191 人重建验证、72 人 REST2 和三病开发五折，不跑外部测试。',
        table(['作业','对应种子 11','状态','已保存','当前轮','更新步','实测峰值 MiB','登记预算 MiB','预计 E20（北京）',
               '实际完训（北京）','读出完成（北京）'], rows)
    ]

    def interval(point, low, high, digits=4):
        return f'{point:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]'

    for tag, item in runs.items():
        if item.get('error'):
            sections.append(f"**{tag} 停止回执**　{item['error']}")
        if 'metrics' not in item:
            continue
        result = item['metrics']
        a, b = result['reconstruction']
        sections.append(f'## {tag}')
        sections.append(table(['指标','s12','s11','配对差 [95% 区间]'],[
            ['固定 191 人 MSE',f"{a['mse']:.6f}",f"{b['mse']:.6f}",
             interval(result['mse_difference'],*result['mse_ci95'],digits=6)],
            ['72 人 REST2',f"{a['rest']:.2f}%",f"{b['rest']:.2f}%",
             interval(*result['rest_difference_pp'],digits=2)+' 点'],
        ]))
        rows = []
        for task, score in result['disease'].items():
            for name, s12, s11, value, ci in zip(METRICS, score['s12'], score['s11'], score['delta'], score['ci95']):
                rows.append([task.upper(), score['n'], name, f'{s12:.4f}', f'{s11:.4f}', interval(value,*ci)])
        sections.append(table(['任务','人数','指标','s12','s11','配对差 [95% 区间]'], rows))
        if result.get('identity'):
            rows = []
            for k, values in result['identity'].items():
                rows.append([DIRECTIONS[k], f"{values['s12']:.2%}", f"{values['s11']:.2%}",
                             interval(100*values['delta'],*(100*x for x in values['ci95']),digits=2)+' 点'])
            sections.append(table(['72 人认人 top-1','s12','s11','配对差 [95% 区间]'], rows))
    return '\n\n'.join(sections)
