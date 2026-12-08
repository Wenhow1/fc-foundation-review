"""Storage layout and admission for cross-atlas jobs owned by the shared pool."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
specs={}
def discover():
    local=root/'runs/task38'
    if all((local/f'X{i}/cpu.json').is_file() for i in range(4)):
        for i in range(4):
            a=f'X{i}';m=local/a/'measure.json';trial='measure-'+a
            specs[trial]=dict(task=38,arm=a,mode='measure',priority=1,cap=8192,done=m)
            if m.exists():
                budget=json.loads(m.read_text())['reserve_mib']
                specs[a]=dict(task=38,arm=a,mode='train',priority=1,cap=budget,done=local/a/'done.json')
                if (local/a/'eligible_for_mismatch.json').exists() and i:
                    specs[a+'R']=dict(task=38,arm=a+'R',mode='train',priority=3,cap=budget,done=local/(a+'R')/'done.json')
    # Task 39 supplies an already tested executable and measured budget per arm.
    for a in ('K1','K1P'):
        p=root/f'ops/task39/{a}.pool.json'
        if p.exists():
            s=json.loads(p.read_text())
            if s['cpu_passed'] and s['reserve_mib']>0:
                specs[a]=dict(task=39,arm=a,mode='train',priority=3,cap=s['reserve_mib'],done=root/f'runs/task39/{a}/done.json')
    return specs
