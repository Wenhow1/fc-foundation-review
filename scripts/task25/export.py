"""Public report uses only final aggregate endpoints from explicitly named writers."""
import json
from pathlib import Path
base = Path(__file__).resolve().parent
names = ['D1-row25-result','Y0-noYale25-result','Y1-noYaleABCD25-result','interaction']
names += [f'heads-{task}-paired' for task in ('asd','adhd','ucla')]
names += [f'brain-gfm-{scope}-{task}-{method}' for scope,tasks in
          [('dev',('asd','adhd','ucla')),('external',('asd','adhd','nyu','ucla'))]
          for task in tasks for method in ('frozen','prompt')]
out = {}
for name in names:
    path = base/(name+'.json')
    if path.exists():
        out[name] = json.loads(path.read_bytes())
print(json.dumps(out,allow_nan=False))
