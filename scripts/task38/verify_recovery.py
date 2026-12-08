"""Read the durable third-epoch artifacts and report only aggregate values."""
import json
from pathlib import Path
import torch
def inspect(d):
 v=d/'resume_verified.json'
 if not v.exists():return {}
 receipt=json.loads(v.read_text())
 out=dict(resumed=receipt,pace=json.loads((d/'pace.json').read_text()) if (d/'pace.json').is_file() else None)
 p=d/'epochs.json'
 if not (p.exists() and (d/'epoch_003.pt').exists()):return out
 rows=json.loads(p.read_text())['history']
 if len(rows)<3:return out
 ck=torch.load(d/'epoch_003.pt',mmap=True,map_location='cpu',weights_only=False)
 assert ck['step']==2244 and [r['epoch'] for r in ck['history']]==[1,2,3]
 row=rows[2];assert type(row['best_now']) is bool
 assert row['hcp']['E']==list(ck['history'][2]['hcp']['E'])
 assert row['v21']['all']['E']==ck['history'][2]['v21']['all']['E']
 assert ck['optimizer']['state'] and all(k in ck for k in ('python_rng','torch_rng','cuda_rng','numpy_rng'))
 out.update(validated=True,epochs=len(rows),epoch3_seconds=row['seconds'],completed=bool((d/'done.json').exists()))
 return out
print(json.dumps({f'X{i}':inspect(Path(f'runs/task38/X{i}')) for i in range(4)}))
