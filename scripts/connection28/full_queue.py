"""Train behind both running C28 arms with a separately measured capacity."""
import math
import subprocess
from launch import b, q, submit, wait, read

def run():
    arm='C28-full'
    root=b/arm
    root.mkdir(exist_ok=True)
    runner=b/'full28/run.sh'
    for stage in ('leak','smoke','smoke'):
        if stage=='smoke' and (root/'smoke/done.json').is_file():
            continue
        subprocess.run(['bash',str(runner),arm,stage],check=True)
    assert read(root/'checks.json')['cells']==26
    assert read(root/'smoke/done.json')==dict(epoch=2,updates=4)
    for a in ('C28-edge','C28-net'):
        assert wait(b/a/'train/done.json')==dict(epoch=20,updates=82260)
    def execute(stage,cap):
        name=f'full28-{stage}'
        submit(dict(id=name,priority='P2',reserve_mib=cap,cwd=str(b),argv=['bash',str(runner),arm,stage,str(cap)],
                    requires_file=None,pace_file=None,reference_seconds=None))
        assert wait(q/'receipts'/(name+'.json'))['returncode']==0
    execute('measure',18432)
    peak=read(root/'measure/capacity.json')['peak_MiB']
    execute('train',math.ceil((peak*1.2+512)/128)*128)
    assert read(root/'train/done.json')==dict(epoch=20,updates=82260)
    for script in ('readout.sh','sites_full.sh'):
        subprocess.run(['bash',str(b/'code'/script),arm],check=True)
if __name__=='__main__':run()
