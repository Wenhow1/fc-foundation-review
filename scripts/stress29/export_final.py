"""Read only finalized aggregate reports for the two requested training arms."""
import json
from pathlib import Path
base=Path('/root/autodl-tmp/fc/runs/arch25')
out={}
for arm in ('D1024-raw','C28-profile'):
    p=base/arm/'train'
    metrics=base/'reports'/('allmetrics-'+arm+'.json')
    if not (p/'done.json').is_file() or not metrics.is_file():continue
    assert json.loads((p/'done.json').read_text())==dict(epoch=20,updates=82260)
    h=json.loads((p/'epochs.json').read_text())['history']
    assert [ep['epoch'] for ep in h]==list(range(1,21)) and (p/'epoch_020.pt').is_file()
    r=json.loads(metrics.read_text())
    assert len(r)==11 and sum(k.endswith('-fivefold') for k in r)==5
    out[arm]=dict(epoch=20,updates=82260,REST1=h[-1]['hcp']['E'][0],REST2=h[-1]['hcp']['E'][1],
                  validation217=h[-1]['v21']['all']['E'],readouts={k:{m:v[m] for m in
                  ('AUROC','ACC','BA','sensitivity','specificity')} for k,v in r.items()})
print(json.dumps(out,allow_nan=False))
