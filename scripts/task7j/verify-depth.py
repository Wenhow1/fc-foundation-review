import json
from pathlib import Path
import torch
d=Path(__file__).resolve().parent/'D0/smoke'
for name in ('epoch_001','epoch_002','best','last'):
    c=torch.load(d/(name+'.pt'),map_location='cpu',weights_only=False)
    assert c['config']['variant']=='D0'
    if name=='last':assert c['epoch']==2 and c['step']==2
(d/'resume_verified.json').write_text(json.dumps(dict(last_epoch=2,steps=2)))
