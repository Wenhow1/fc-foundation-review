"""Render preregistered identity-weight checks in the M2 identity section."""
from datetime import datetime, timedelta, timezone

DISPLAY={
    'ID-C3ns-lambda0.01':'ID-C3ns-λ0.01',
    'ID1a-lambda0.01':'ID1a-λ0.01',
    'ID-C3ns-lambda0.001':'ID-C3ns-λ0.001',
}


def render(rows,table):
    if not rows:
        return ''
    state={'running':'在跑','readout':'E20 后 CPU 读出','complete':'读出已验收','failed':'保护停或短测失败',
           'readout_failed':'读出失败待核','gpu_gate':'CPU 通过，显存准入','cpu_gate':'CPU 跨轮短测'}
    records=[];paired=[];curves=[];thresholds=[]
    tz=timezone(timedelta(hours=8))
    for tag,row in rows.items():
        ref=row['main'] if row['main']!='C2' else 'C2-s11'
        saved=len(row['history'])
        p=row['progress']
        eta=datetime.fromtimestamp(row['eta'],tz).strftime('%m-%d %H:%M') if row.get('eta') else '—'
        r=row.get('reconstruction',{})
        idr=row.get('identity',{})
        rec=[DISPLAY.get(tag,tag),ref,state[row['state']],f'{saved}/20',p.get('epoch','—'),eta,
             f'{r["rest"]:.2f}' if r else '—',
             f'{idr["same_forward"]:.2%} / {idr["same_reverse"]:.2%}' if idr else '—',
             f'{idr["cross_forward"]:.2%} / {idr["cross_reverse"]:.2%}' if idr else '—',
             ' / '.join(f'{z["auc"]:.4f}' for z in [row['tasks'][t] for t in ('asd','adhd','ucla')]) if row.get('tasks') else '—']
        if row.get('decision'):
            v=row['decision']
            rec.append('强成功' if v['strong'] else '有效' if v['effective'] else '未达到有效')
            thresholds.append([DISPLAY[tag],ref,f'{v["rest_difference_pp"]:+.2f}',f'{v["lower_ci_top1"]:+.2%}',
                              ' / '.join(f'{x:.4f}' for x in v['loss_e1_e3_e20']),
                              '通过' if v['nonsaturated'] else '未通过'])
        else:
            rec.append('待完整读出')
        records.append(rec)
        for anchor,dif in row.get('contrasts',{}).items():
            d,lo,hi=dif['equal_same_cross']
            s=row['scores'].get(anchor,{})
            def cell(z):
                return f'{z[0]:+.4f} [{z[1]:+.4f}, {z[2]:+.4f}]'
            paired.append([DISPLAY[tag],DISPLAY.get(anchor,'C2-s11' if anchor=='C2' else anchor),
                           f'{d:+.2%} [{lo:+.2%}, {hi:+.2%}]',
                           cell(s['rest_difference_pp']) if s else '—',
                           *[cell([s[t]['delta'][0],*s[t]['ci'][0]]) if s else '—' for t in ('asd','adhd','ucla')]])
        for h in row['history']:
            curves.append([DISPLAY[tag],h['epoch'],*[f'{h[k]:.5f}' if h[k] is not None else '—'
                           for k in ('infonce_unweighted','batch_top1','projection_subject_sd',
                                     'gradient_norm_ratio','gradient_norm_ratio_weighted','val_recon')]])
    text=['## 任务单 17 · 权重补实验',
          '单种子、初步。认人判据使用同图与跨图各占一半，每类取双向平均，按同一批 72 人配对重抽。'
          'E20 未到或读出尚未齐时保留在跑状态。预计时间均为北京时间。',
          table(['作业','主对照','状态','已保存','当前轮','预计 E20','REST2 %','认人同图正向/反向',
                 '认人跨图正向/反向','ASD/ADHD/UCLA AUROC','判定'],records)]
    if paired:
        text.append(table(['作业','参照','认人配对差 [95% CI]','REST2 差（百分点）','ΔASD AUROC','ΔADHD AUROC','ΔUCLA AUROC'],paired))
    if thresholds:
        text.append(table(['作业','主对照','REST2 差（点）','认人差区间下界','InfoNCE E1/E3/E20','前 3 轮未饱和'],thresholds))
    if curves:
        text.append(table(['作业','轮','未加权 InfoNCE','批内 top-1','投影跨人 SD','未加权梯度比',
                        '乘 λ 后梯度比','固定 191 人 MSE'],curves))
    return '\n\n'.join(text)
