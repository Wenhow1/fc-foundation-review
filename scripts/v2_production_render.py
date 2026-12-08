"""Make a reviewable stage report from an allowlisted aggregate receipt."""
import json,sys
from pathlib import Path
def render(name,data):
    r=['# 任务18 · '+name,'']
    if 'failure' in name or 'failed_' in name:return '\n'.join(r+['该阶段异常，已停止，未自动重跑；见服务器本组日志。',''])
    order=lambda a:sorted(a,key=int)
    ss=data['seeds']
    if name.startswith('launch'):
        r+=['首个完整轮次的实测值；训练完成时间按剩余19轮外推，未含ABIDE探针。','',
            '|种子|GPU UUID|进程显存 MiB|峰值 reserved MiB|分钟/轮|预计训练结束（+08）|','|---|---|---:|---:|---:|---|']
        for s in order(ss):
            z=ss[s];r.append(f"|{s}|{z['device']['uuid']}|{z['memory_MiB']}|{z['reserved_peak_MiB']:.0f}|{z['epoch_minutes']:.2f}|{z['eta_train_end']}|")
        r+=['',f"排队：{data['queued']}；失败：{data['failed']}。首200步学习率、损失及梯度均通过检查的种子才列入表。"]
    else:
        r+=['E 单位 %；差 V2−任务10 S2 单位百分点，配对95%区间按相同72人重抽。','',
        '|比较点|种子|扫描|v2 E|任务10 S2 E|差 [95% CI]|','|---|---:|---|---:|---:|---:|']
        points=[('16680','同更新数16680'),('33360','同更新数33360'),('41130','同轮数10'),('82260','同轮数20')] if name=='final' else [('16680','同更新数16680')]
        for k,label in points:
            for s in order(ss):
                z=(ss[s]['comparisons'][k] if name=='final' else ss[s])['results']['overall']
                for j,scan in enumerate(['REST1','REST2']):
                    l,h=z['CI95'][j];r.append(f"|{label}|{s}|{scan}|{z['v2_E'][j]:.3f}|{z['task10_E'][j]:.3f}|{z['delta_pp'][j]:+.3f} [{l:+.3f}, {h:+.3f}]|")
            if name=='final':
                for j,scan in enumerate(['REST1','REST2']):
                    vals=[item['comparisons'][k]['results']['overall']['delta_pp'][j] for item in ss.values()]
                    r.append(f"|{label} 跨种子均差/极差|全部|{scan}|—|—|{sum(vals)/3:+.3f} / {max(vals)-min(vals):.3f}|")
        if name=='final':
            r+=['','## v2 单扫描验证（第20轮）','','|队列×图谱|训练/验证人数|均值基线 MSE|PCA E|模型 E（种子11 / 12 / 13）|','|---|---:|---:|---:|---|']
            for cell,z in sorted(data['v2_train_baselines'].items()):
                v=[ss[s]['epochs'][-1]['v2']['cell/'+cell]['E'] for s in order(ss)]
                fmt=lambda x:'NA' if x is None else f'{x:.3f}'
                r.append(f"|{cell}|{z['train']}/{z['validation']}|{z['mean_MSE']:.6f}|{fmt(z['PCA_E'])}|"+' / '.join(map(fmt,v))+'|')
            r+=['','## ABIDE-I 冻结探针（仅参考）','','436人中409人进入无标签训练、21人属于v2验证，不能当作独立外测。','',
                '|图谱|原始 FC r AUROC|冻结探针（种子11 / 12 / 13）|','|---|---:|---|']
            for a,x in data['raw_FC_AUROC'].items():r.append(f'|{a}|{x:.4f}|'+ ' / '.join(f"{ss[s]['abide'][a]['AUROC']:.4f}" for s in order(ss))+'|')
            r+=['','附件含逐轮、逐图谱配对结果、队列与图谱汇总、注意力和时长；比较为描述性，不据此选种子或轮次。']
    return '\n'.join(r+['',f'[聚合数值]({name}.json)',''])
if __name__=='__main__':
    p=Path(sys.argv[1]);p.with_suffix('.md').write_text(render(p.stem,json.loads(p.read_text())))
