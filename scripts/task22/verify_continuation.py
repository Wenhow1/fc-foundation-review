"""Check the E20+1 and E20+2 round boundaries and persisted Adam state."""
import math
from pathlib import Path
import sys

import torch

Q = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Q))
from external16.protocol import read, write

folder = Path(sys.argv[1])
rows = read(folder/'metrics.json')[20:]
lineage = read(folder/'parent.json')
assert [row['epoch'] for row in rows]==[21,22]
assert [row['updates'] for row in rows]==[4661,4662]
winner = min(rows,key=lambda row:row['val_recon'])
for name,row in [('epoch_021',rows[0]),('epoch_022',rows[1]),('last',rows[1]),('best',winner)]:
    ck = torch.load(folder/f'{name}.pt',map_location='cpu',weights_only=False,mmap=True)
    assert ck['history'][-1]==row and ck['epoch']==row['epoch'] and ck['step']==row['updates']
    assert ck['config']['continuation']==lineage
    assert max(int(state['step']) for state in ck['optimizer']['state'].values())==row['updates']
    assert ck['best']==min(v['val_recon'] for v in rows[:ck['epoch']-20])
for row in rows:
    probe = read(folder/f"probe-{row['updates']:06}.json")
    assert probe['finite'] and probe['prediction_sd']>0
    assert all(math.isfinite(v) for v in [probe['prediction_sd'],row['val_recon'],*row['train']])
assert read(folder/'done.json')['updates']==4662
first = read(folder/'first-lr.json')
assert math.isclose(first['actual'],lineage['lr_per_person']*16/233,rel_tol=1e-12)
write(folder/'restore-verified.json',dict(parent=lineage,first_lr=first,
      checkpoints=[dict(epoch=v['epoch'],updates=v['updates'],mse=v['val_recon']) for v in rows]))
