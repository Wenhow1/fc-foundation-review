from pathlib import Path
import sys
fc=Path('/root/autodl-tmp/fc');sys.path.insert(0,str(fc/'queue'))
from submit import submit
arm=sys.argv[1];assert arm in ('F0c','F1c','F1Gc','F1GRc')
submit(dict(id='t31c-'+arm,cwd=str(fc),argv=['/bin/bash',str(fc/'ops/fusion31c/autodl.sh'),arm],priority='P3',requires_file=None,reserve_mib=6400,pace_file=str(fc/'runs/task31c'/arm/'pace.json'),reference_seconds=None))
