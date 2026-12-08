import json,math,sys
from pathlib import Path

root=Path('/root/autodl-tmp/fc')
sys.path.insert(0,str(root/'queue'))
from submit import submit
arm,stage=sys.argv[1:]
assert arm in ('KFull','KSelect','KRandom') and stage in ('measure','train')
b=root/'runs/arch25'
cap=12032
if stage=='train':
    assert json.loads((root/'queue/receipts'/f'know512-{arm}-measure.json').read_text())['returncode']==0
    peak=json.loads((b/arm/'measure/capacity.json').read_text())['peak_MiB']
    cap=math.ceil((peak*1.2+512)/128)*128
submit(dict(id=f'know512-{arm}-{stage}',priority='P4',reserve_mib=cap+1536,cwd=str(b),
            argv=['bash',str(b/'know512/run.sh'),arm,stage,str(cap)],requires_file=None,pace_file=None,reference_seconds=None))
