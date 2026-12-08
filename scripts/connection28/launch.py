"""Run correctness gates on CPU now, dispatch each measured GPU run behind the D screens."""
import fcntl,json,math,subprocess,sys,time
from pathlib import Path
b=Path('/root/autodl-tmp/fc/runs/arch25');q=b.parents[1]/'queue'
sys.path.insert(0,str(q))
from submit import submit
arms=('C28-profile','C28-edge','C28-net')

def read(p):return json.loads(p.read_text())
def wait(p):
    while not p.exists():time.sleep(20)
    return read(p)
def ticket(a,stage,cap):
    name=f'connection28-{a}-{stage}'
    submit(dict(id=name,priority='P3',reserve_mib=cap,cwd=str(b),argv=['bash',str(b/'connection28/run.sh'),a,stage,str(cap)],
                requires_file=str(b/'D1024-2L/train/done.json'),pace_file=None,reference_seconds=None))
    return q/'receipts'/(name+'.json')
def run(a):
    d=b/a;d.mkdir(exist_ok=True)
    lock=(d/'dispatch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cpu=(b/'connection28/cpu.lock').open('a')
    with cpu:
        fcntl.flock(cpu,fcntl.LOCK_EX)
        for mode in ('leak','smoke','smoke'):
            if mode=='smoke' and (d/'smoke/done.json').exists():continue
            subprocess.run(['bash',str(b/'connection28/run.sh'),a,mode],check=True)
        assert read(d/'smoke/done.json')==dict(epoch=2,updates=4)
    for main in ('D1024-2L','D1024-1L','D512-2L'):wait(b/main/'train/done.json')
    assert wait(ticket(a,'measure',12288))['returncode']==0
    peak=read(d/'measure/capacity.json')['peak_MiB']
    cap=math.ceil((peak*1.2+512)/128)*128
    assert wait(ticket(a,'train',cap))['returncode']==0
    assert read(d/'train/done.json')==dict(epoch=20,updates=82260)
    for script in ('readout.sh','sites_full.sh'):
        subprocess.run(['bash',str(b/'code'/script),a],check=True)
if __name__=='__main__':run(sys.argv[1])
