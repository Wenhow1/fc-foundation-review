"""Assemble aggregate-only decisions after completion of the four existing CPU evaluations."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT=Path('/root/autodl-tmp/fc/runs/task38')
ARMS=('X0','X1','X2','X3')
TASKS=('asd','adhd','sz_cobre','sz_ucla','sz_pooled')

def read(p):return json.loads(p.read_text())
def table(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def ci(v):return f'{v[0]:+.5f} [{v[1]:+.5f}, {v[2]:+.5f}]'
def main():
    out=ROOT/'reports/final';out.mkdir(parents=True,exist_ok=True)
    probes=[];transfers=[];diagnostics=[];heldout=[];rest={};decisions={}
    for a in ARMS:
        p=ROOT/a
        assert (p/'evaluated.ok').exists() and read(p/'done.json')['epoch']==10
        verification=read(p/'shared/reports/verification.json')
        assert verification['fold_files']==50
        hist=read(p/'epochs.json')['history'];assert len(hist)==10
        rest[a]=float(np.mean([r['hcp']['E'][1] for r in hist[-3:]]))
        with np.load(p/'probes/asd.private.npz') as test:assert len(test['p'])>0
        for task in TASKS:
            with np.load(p/'probes'/(task+'.private.npz')) as z:
                assert len(set(z['keys'].tolist()))==len(z['y']) and np.isfinite(z['p']).all()
                probes.append(dict(arm=a,task=task,people=len(z['y']),AUROC=roc_auc_score(z['y'],z['p'])))
        for name,rows in [('transfer_two_references',transfers),('retrieval',diagnostics)]:
            with (p/'shared/reports'/(name+'.tsv')).open() as f:
                rows.extend(dict(arm=a,**r) for r in csv.DictReader(f,delimiter='\t') if r['model']=='ckpt1')
        heldout.extend(dict(arm=a,**r) for r in read(p/'heldout_retrieval.json')['retrieval'])
        if a!='X0':decisions[a]=read(p/'comparison_X0.json')
    assert len(transfers)==4*28 and len(probes)==20
    for r in probes:
        z=decisions.get(r['arm'],{}).get('AUROC',{}).get(r['task'],[0.,0.,0.])
        r.update(delta_vs_X0=z[0],CI_low=z[1],CI_high=z[2])
    table(out/'probes.tsv',probes);table(out/'transfer.tsv',transfers)
    table(out/'seen_retrieval.tsv',diagnostics);table(out/'heldout_retrieval.tsv',heldout)
    (out/'decision.json').write_text(json.dumps(decisions,indent=2))
    lines=['# 任务 38 最终报告','', '四臂种子 11 均完成 10 轮。前两项关键证据来自未参训的 251 人对齐评估和 72 名开发者的第 8–10 轮平均 REST2。冻结探针采用原五折，以每人的折外预测计算 AUROC。','',
           '|臂|对齐改善 [配对 95% 区间]|REST2 (%)|相对 X0（点）|五探针平均 AUROC|配对显著胜出的任务数|',
           '|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        d=decisions.get(a,{});gain=rest[a]-rest['X0']
        mean=np.mean([r['AUROC'] for r in probes if r['arm']==a])
        lines.append(f"|{a}|"+(ci(d['heldout_alignment']['paired']['pooled']) if d else '参照')+f"|{rest[a]:.3f}|{gain:+.3f}|{mean:.4f}|"+(str(d['positive_CI']) if d else '—')+'|')
    assert not any(d['pass123'] for d in decisions.values())
    assert decisions['X1']['heldout_alignment']['pass1'] and all(not d['heldout_alignment']['pass1'] or d['REST2_pp']<-.5 for d in decisions.values())
    lines+=['','**本轮结论：无一组成立。** X1 的对齐改善通过，但 REST2 下降超过 0.5 个百分点。X2 的 REST2 达标，对齐区间跨零。X3 的对齐和 REST2 均未达标。没有符合启动错配臂的候选；X1 通过第 1 条，因此四倍 λ 的触发条件也未满足。下一轮等待人工决定。','','## 五个冻结探针（描述性）','','|任务|X0|X1|X2|X3|','|---|---:|---:|---:|---:|']
    for task in TASKS:lines.append('|'+task+'|'+'|'.join(f"{r['AUROC']:.4f}" for r in probes if r['task']==task)+'|')
    lines+=['','[逐任务样本量、AUROC 与相对 X0 的配对 95% 区间](probes.tsv) · [迁移 AUROC 与平衡准确率的两种参照差及区间](transfer.tsv)','','迁移比较使用同一组人员与五折。A→B 减 A→A 衡量固定训练图谱时更换测试图谱的损失；A→B 减 B→B 固定测试图谱。下游队列包含参与无标签一致性训练的人员，其认人和迁移结果用于描述。','', '[未见人员原始及居中认人](heldout_retrieval.tsv) · [下游队列认人及几何指标](seen_retrieval.tsv) · [逐条判定](decision.json)']
    lines+=['','## 跨图谱迁移（描述性）','','|臂|A→B 减 A→A 平均 AUROC 差（百分点）|低于 A→A 的方向数|低于 B→B 的方向数|','|---|---:|---:|---:|']
    for a in ARMS:
        source=[];target=[]
        for r in transfers:
            if r['arm']!=a:continue
            src=r['readout'].split('>')[0]
            dest=source if r['reference']==src+'>'+src else target
            dest.append(float(r['AUROC']))
        assert len(source)==len(target)==14
        lines.append(f"|{a}|{100*np.mean(source):+.3f}|{sum(v<0 for v in source)}/14|{sum(v<0 for v in target)}/14|")
    lines+=['','14 个方向等权，SZ 合并与两个单中心队列存在人员重叠，平均点差仅作描述。逐方向配对区间见迁移表。']
    (out/'exposure.tsv').write_bytes((ROOT/'X0/shared/reports/pair_exposure.tsv').read_bytes())
    lines+=['','[逐任务下游样本数及与一致性训练的重叠人数](exposure.tsv)']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
