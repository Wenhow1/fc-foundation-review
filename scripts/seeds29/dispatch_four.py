import fcntl,json,math,shutil,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dispatch import b,q,read,submit,wait,record

arms=['E2-seed12','D512-2L-seed12','E2-seed13','D512-2L-seed13']
runner=b/'seeds29/run.sh'
def check(arm):
    d=b/arm
    d.mkdir(exist_ok=True)
    for _ in range(2):
        if not (d/'smoke/done.json').exists():
            subprocess.run(['bash',str(runner),arm,'smoke'],check=True)
    assert read(d/'smoke/done.json')==dict(epoch=2,updates=4)
    record(d,{'stage':'waiting for C28-full frozen readouts'})

def train(arm):
    base=arm.rsplit('-seed',1)[0]
    peak=read(b/base/'measure/capacity.json')['peak_MiB']
    cap=math.ceil((peak*1.2+512)/128)*128
    while shutil.disk_usage(b).free<3*2**30:time.sleep(30)
    name='rep29-'+arm
    submit(dict(id=name,priority='P2',reserve_mib=cap,cwd=str(b),argv=['bash',str(runner),arm,'train',str(cap)],
                requires_file=str(b/'reports/allmetrics-C28-full.json'),pace_file=None,reference_seconds=None))
    record(b/arm,{'stage':'training ticket submitted','base_peak_MiB':peak,'budget_MiB':cap})
    assert wait(q/'receipts'/(name+'.json'))['returncode']==0
    assert read(b/arm/'train/done.json')==dict(epoch=20,updates=82260)
    return arm

def probes(arm):
    for entry in ('readout.sh','sites_full.sh'):
        subprocess.run(['bash',str(b/'code'/entry),arm],check=True)
    assert len(read(b/'reports'/('allmetrics-'+arm+'.json')))==11
    record(b/arm,{'stage':'complete'})

if __name__=='__main__':
    from concurrent.futures import as_completed
    lock=(b/'seeds29/dispatch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with ThreadPoolExecutor(max_workers=2) as cpu:list(cpu.map(check,arms))
    assert wait(b/'C28-full/train/done.json')==dict(epoch=20,updates=82260)
    assert len(wait(b/'reports/allmetrics-C28-full.json'))==11
    with ThreadPoolExecutor(max_workers=3) as gpu,ThreadPoolExecutor(max_workers=1) as cpu:
        training=[gpu.submit(train,a) for a in arms]
        fits=[cpu.submit(probes,t.result()) for t in as_completed(training)]
        for f in fits:f.result()
    p=b/'seeds29/four-finished.json';tmp=p.with_suffix('.new');tmp.write_text(json.dumps(arms));tmp.replace(p)
