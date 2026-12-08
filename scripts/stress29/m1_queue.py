"""Launch measured M1 alongside C28-full behind both current trainings."""
import math
import subprocess
from dispatch import b,q,submit,wait,read,record,follow

arm='M1'
out=b/arm
out.mkdir(exist_ok=True)
runner=b/'stress29/m1.sh'
record(out,dict(stage='CPU gates'))
for stage in ('leak','smoke','smoke'):
    if stage=='smoke' and (out/'smoke/done.json').exists():continue
    subprocess.run(['bash',str(runner),arm,stage],check=True)
assert read(out/'checks.json')['cells']==26
assert read(out/'smoke/done.json')==dict(epoch=2,updates=4)
record(out,dict(stage='waiting for raw and profile'))
for predecessor in ('D1024-raw','C28-profile'):
    assert wait(b/predecessor/'train/done.json')==dict(epoch=20,updates=82260)
def job(stage,cap):
    name='stress29-M1-'+stage
    submit(dict(id=name,priority='P2',reserve_mib=cap,cwd=str(b),argv=['bash',str(runner),arm,stage,str(cap)],
                requires_file=None,pace_file=None,reference_seconds=None))
    return q/'receipts'/(name+'.json')
assert wait(job('measure',10240))['returncode']==0
peak=read(out/'measure/capacity.json')['peak_MiB']
cap=math.ceil((peak*1.2+512)/128)*128
record(out,dict(stage='queued training',capacity_peak_MiB=peak,budget_MiB=cap))
assert wait(job('train',cap))['returncode']==0
assert read(out/'train/done.json')==dict(epoch=20,updates=82260)
follow(arm)
