"""Deliver this run's first measured launch estimate to the private project and local desktop once."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

def cmd(*args,cwd=None):
    return subprocess.check_output(args,cwd=cwd,timeout=100,stderr=subprocess.PIPE)

def render(data):
    lines=['# 任务 23 首组启动回报','',f"M1 上卡于 {data['m1_started']}。估计取于 {data['time']}，M1 已实际训练 {data['m1_observed_updates']} 步。以下时间均为 UTC+8，指训练及轮末评估完成。",'',
           '|组|状态|估计分钟/轮|预计完成窗口|','|---|---|---:|---|']
    for tag,v in data['groups'].items():
        rate=v.get('rate_min')
        interval=' 至 '.join(v.get('finish_window',[])) or v.get('ended_at','—')
        state={'training':'训练中','queued':'排队','completed training':'已完成训练','failed':'出错'}.get(v['state'],v['state'])
        lines.append(f"|{tag}|{state}|{rate:.1f}|{interval}|" if rate is not None else f"|{tag}|{state}|—|{interval}|")
    lines+=['','已启动组优先用实际步速；任务 23 的轮末评估预留 4%。无独立步速的 M2 参照 M1；M3、M4 优先按同输入短测比值折算，尚无短测时暂按 M1 轮时的 1.5 倍估计。窗口较早端假定可按显存顺序补位、轮时是估值的 90%；较晚端假定此后暂停开新组直到任务 22 结束、轮时是估值的 130%。限流、并发变化和未运行组的实际轮速均会影响完成时间。']
    return '\n'.join(lines)+'\n'

def main(repo,bridge,receipt):
    while not receipt.exists():
        try:
            raw=cmd(bridge,'cat /root/autodl-tmp/fc/runs/task23/aggregate/first_launch.json')
            data=json.loads(raw)
            assert set(data['groups'])=={f'C{c}_{s}' for c in (0,5) for s in (11,12,13)}|{'M1','M2','M3','M4'}
            with tempfile.TemporaryDirectory() as tmp:
                wt=Path(tmp)/'repo';cmd('git','fetch','-q','origin','main',cwd=repo)
                cmd('git','worktree','add','-q','--detach',str(wt),'origin/main',cwd=repo)
                try:
                    name='reports/multiview_v1/first_launch.md';p=wt/name
                    if not p.is_file():
                        p.write_text(render(data));(p.with_suffix('.json')).write_bytes(raw)
                        with (wt/'docs/status.md').open('a') as f:f.write('\n任务 23 的 M1 已启动。[各组实测和预计完成时间](../reports/multiview_v1/first_launch.md)\n')
                        cmd('git','add',name,str(Path(name).with_suffix('.json')),'docs/status.md',cwd=wt)
                        cmd('git','diff','--cached','--check',cwd=wt)
                        cmd('git','commit','-qm','Report first multiview launch and completion estimates',cwd=wt)
                        cmd('git','push','origin','HEAD:main',cwd=wt)
                    revision=cmd('git','log','-1','--format=%H','--',name,cwd=wt)
                finally:cmd('git','worktree','remove','--force',str(wt),cwd=repo)
            receipt.write_bytes(revision)
            windows=[tag+' '+'–'.join(x[5:] for x in data['groups'][tag].get('finish_window',[])) for tag in ('M1','M2','M3','M4')]
            script='on run argv\n display notification (item 1 of argv) with title "任务 23 · M1 已启动"\nend run'
            subprocess.run(['osascript','-e',script,'，'.join(windows)],check=False)
        except (OSError,ValueError,subprocess.SubprocessError):time.sleep(60)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
