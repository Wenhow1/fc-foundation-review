"""Process each registered pair after both exact-match receipts arrive."""
import json
import time
from pathlib import Path
from paired_auc import compare,read

base=Path('/root/autodl-tmp/fc/runs/arch25')
audit=base/'reports/probability_audit'
dest=base/'reports/refit-paired-1128.json'
private=base/'private/probabilities'
arms=['D1024-2L','D1024-1L','D512-2L','E22','E2']
pairs=[]
for i,a in enumerate(arms):
    for b in arms[i+1:]:
        pairs.append((f'site/{a}/asd-original',f'site/{b}/asd-original'))
for arm in ('D1024-2L','E2'):
    for task in ('adhd','sz_cobre','sz_ucla','sz_pooled'):
        prefix=f'slots45/{arm}/{task}/fivefold/'
        for suffix in ('','-MLP-0.2','-MLP-0.5'):
            pairs.append((prefix+'slots'+suffix,prefix+'flat'+suffix))
        for method in ('slots','flat'):
            for p in ('0.2','0.5'):
                pairs.append((prefix+method,prefix+method+'-MLP-'+p))
out=json.loads(dest.read_text()) if dest.exists() else {}
while len(out)<len(pairs):
    for a,b in pairs:
        key=f'{a} minus {b}'
        files=[audit/(str(k)+'.json') for k in (a,b)]
        if key in out or not all(p.is_file() for p in files):
            continue
        checks=[json.loads(p.read_text()) for p in files]
        if all(c['match'] for c in checks):
            out[key]=compare(*[read(private/(k+'.csv')) for k in (a,b)])
        else:
            out[key]={'mismatch':checks}
        tmp=dest.with_suffix('.partial')
        tmp.write_text(json.dumps(out,indent=2,allow_nan=False))
        tmp.replace(dest)
    if len(out)<len(pairs):
        time.sleep(15)
