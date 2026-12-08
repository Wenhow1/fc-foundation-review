"""Recompute from the public frozen screening inputs, never from confirmation results."""
import hashlib
import json
from pathlib import Path
from decide import choose

ADOPTED='2026-11-21T01:15:00+08:00'
def materialize(directory):
    src=directory/'decision.json'
    old=json.loads(src.read_text())
    assert choose(old['values'])['winner']==old['winner']
    d=choose(old['values'],amend1=True)
    d.update(amendment=1,adopted=ADOPTED,protocol_commit='14e82e2',original_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
             original_winner=old['winner'],control_reused=old['control_reused'])
    lines=['# 任务 29 · 修订一','',f"登记时间 {ADOPTED}。已查看筛选结果，确认尚未启动。原规则结果保存在 decision.json。",
           '',f"胜出组 **{d['winner']}**。总体门槛通过：{d['normal_gate']['passed']}。",
           '','|比较（组减对照）|72 人 REST2 差（百分点）|改善格数|217 人总体差（百分点）|REST2 条件|逐格条件|通过|',
           '|---|---:|---:|---:|---|---|---|']
    def row(a,b,x):
        lines.append(f"|{a}−{b}|{x['delta_pp']:+.4f}|{x['cells_improved']}/26|{x['overall_delta_pp']:+.4f}|{x['hcp_pass']}|{x['internal_pass']}|{x['passed']}|")
    for a,x in d['normal_gate']['comparisons'].items():row(a,'V0（第 10 轮）',x)
    for a,z in d['arms'].items():
        for b,x in z['comparisons'].items():row(a,b+'（三轮均值）',x)
    lines+=['','|组|第 10 轮 REST2|第 8–10 轮均值|217 人总体|异常标志|可胜出|','|---|---:|---:|---:|---|---|']
    for a,v in d['values'].items():
        avg='—' if v['last_only'] else f"{v['mean']:.4f}"
        lines.append(f"|{a}|{v['final']:.4f}|{avg}|{v['overall']:.4f}|{v['flags']}|{d['arms'].get(a,{}).get('eligible','基线')}|")
    lines+=['','V1 的第 10 轮异常，门槛和简单组比较均排除 V1。V2、V3 因此无合格简单组需比较；V4 须同时通过对 V2、V3 的两项比较。']
    for ext,data in [('md','\n'.join(lines)+'\n'),('json',json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')]:
        path=directory/('decision_amend1.'+ext)
        if path.exists():assert path.read_text()==data
        else:
            tmp=path.with_suffix('.tmp');tmp.write_text(data);tmp.replace(path)
if __name__=='__main__':
    import sys
    materialize(Path(sys.argv[1]))
