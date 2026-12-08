"""Run R4-independent original five-task probes and publish three-seed statistics."""
import csv
import fcntl
import json
import subprocess
import time
from statistics import mean,stdev
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
B=Path('/root/autodl-tmp/fc/runs/arch25')
D=B/'wide30';BASE='D1024-2L'
TASKS=('asd','adhd','sz_cobre','sz_ucla','sz_pooled')
def read(p):return json.loads(p.read_text())
def probe(seed):
    arm=f'{BASE}-seed{seed}'
    while not (B/arm/'train/done.json').exists():time.sleep(15)
    assert read(B/arm/'train/done.json')==dict(epoch=20,updates=82260)
    with (D/f'readout{seed}.log').open('a') as log:
        if not (B/'reports'/(arm+'.json')).exists():
            subprocess.run(['bash',str(B/'code/readout.sh'),arm],check=True,stdout=log,stderr=subprocess.STDOUT)
        subprocess.run(['bash',str(B/'code/sites_full.sh'),arm],check=True,stdout=log,stderr=subprocess.STDOUT)
    assert len(read(B/'reports'/f'allmetrics-{arm}.json'))==11
def main():
    lk=(D/'readout.lock').open('a');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with ThreadPoolExecutor(max_workers=2) as cpu:list(cpu.map(probe,(12,13)))
    from tuesday_tables import arch,summarize,emit,TITLES
    import tuesday_tables
    out=D/'public';out.mkdir(exist_ok=True)
    tuesday_tables.OUT=out
    TITLES['seeds']='D1024-2L 的三个训练种子在五折与 ASD 留站上如何变化？'
    arms=[BASE,BASE+'-seed12',BASE+'-seed13']
    sheets=[arch(a) for a in arms]
    stats=[]
    for rows in zip(*sheets):
        assert len({r[1:4] for r in rows})==1
        _,task,protocol,n,*_=rows[0]
        stats.append(summarize(BASE,task,n,protocol,[r[4] for r in rows]))
    emit('seeds',stats)
    values={}
    for a in arms:
        d=read(B/'reports'/f'allmetrics-{a}.json')
        h=read(B/a/'train/epochs.json')['history']
        assert len(h)==20
        values[a]=dict(REST2=h[-1]['hcp']['E'][1],five_mean=mean(d[k+'-fivefold']['AUROC'] for k in TASKS),ASD_site=d['asd-original']['AUROC'])
    across={k:dict(mean=mean(r[k] for r in values.values()),sd=stdev(r[k] for r in values.values())) for k in values[BASE]}
    (out/'seeds.json').write_text(json.dumps(dict(by_seed=values,across=across),indent=2,allow_nan=False))
    (out/'done.json').write_text(json.dumps(dict(seeds=[11,12,13],rows=len(stats))))
if __name__=='__main__':main()
