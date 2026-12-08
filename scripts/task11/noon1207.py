"""Render the one-time task status table at the 12-07 noon checkpoint."""
from datetime import datetime, timedelta, timezone

from mask20_results import STATES

BEIJING = timezone(timedelta(hours=8))


def render(a,table):
    rows=[]
    def row(name,state,detail='—',eta=None):
        predicted=(datetime.fromtimestamp(eta,BEIJING).strftime('%m-%d %H:%M') if eta else
                   '—' if state=='已完成' or state.startswith('已停止') else '待实测估时')
        rows.append([name,state,detail,predicted])
    tg={'running':'进行中（训练）','readout':'进行中（CPU 读出）','accepted':'已完成',
        'waiting':'未开始','failed':'已停止'}
    for tag,r in a['task15_tg1'].items():
        row(tag,tg[r['state']],f"已保存 E{r['epoch']}/20",r.get('estimated_e20'))
    ids={'running':'进行中（训练）','readout':'进行中（CPU 读出）','complete':'已完成',
         'gpu_gate':'未开始','cpu_gate':'未开始','failed':'已停止','readout_failed':'已停止（读出失败）'}
    for tag,r in a['task17'].items():
        row(tag,ids[r['state']],f"已保存 E{len(r['history'])}/20",r.get('eta'))
    d=a.get('depth_recheck_status',{})
    row('旧 D512 / D1024 REST2','已完成' if d.get('state')=='complete' else
        '已停止' if d.get('state')=='failed' else '进行中',f"{d.get('done',0)}/72 人")
    for tag,r in a['task19']['arms'].items():
        s=r['state']
        state=('已完成' if s=='读出已验收' else '进行中（CPU 读出）' if s.startswith('E20') else
               '进行中（训练）' if s=='在跑' else '已停止' if s.startswith('保护') else '未开始')
        row(tag,state,f"已保存 E{r['completed_blocks']}/20",r.get('eta'))
    for tag,r in a['task20']['models'].items():
        row(tag,STATES[r['state']],f"训练已更新 {r.get('updates',0):,} 步",r.get('eta'))
    p=a.get('task18_progress',{})
    detail=('已交付同人汇总' if a.get('task18') else
            f"{p.get('atlas',p.get('phase','等待回执'))} {p.get('done','—')}/{p.get('total','—')}")
    phase=p.get('phase')
    if a.get('task18'):
        state='已完成'
    elif phase in ('source_gate','download_and_qc','prepared','scoring'):
        state='进行中'
    elif phase and 'blocked' in phase:
        state='已停止，待核'
    else:
        state='未开始'
    row('任务单 18',state,detail)
    row('TG1 s12','未开始','等任务单 15 门槛和文皓确认')
    return ('## 12 月 7 日 12:00 午间快照\n\n'
            '以下为北京时间 12:00 的只读进度。预计时间为当时的 E20 外推，CPU 读出可能另需时间。'
            '无近期可用于估时的回执标为待实测。快照之后，正文仍按验收结果滚动更新。\n\n'
            +table(['任务','状态','实测进度或门槛','预计时间（北京）'],rows))
