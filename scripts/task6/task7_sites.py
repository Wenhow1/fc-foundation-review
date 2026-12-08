"""Export development-only recruiting site labels to the two private training hosts."""
import json
from pathlib import Path
from collections import Counter
r=Path('/root/autodl-tmp/fc/runs')
rows=json.loads((r/'task6-dev20-full/manifest.json').read_text())['tasks']['adhd']
dev={x['key'] for x in rows}
out={x['key']:x['site'] for x in json.loads((r/'task30/private/adhd.json').read_text()) if x['key'] in dev}
assert len(rows)==len(out)==416
assert Counter((out[x['key']],x['y']) for x in rows if out[x['key']] in ('PKU','KKI'))=={('PKU',1):78,('PKU',0):116,('KKI',1):22,('KKI',0):61}
print(json.dumps(out,sort_keys=True))
