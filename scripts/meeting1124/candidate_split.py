"""Make a draft panel from existing development rosters. No FC or sealed files."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

base = Path('/data2/project-user/neurostorm_2d/fc_foundation')
dest = base/'meeting1124_candidates'
os.umask(0o077)
dest.mkdir(exist_ok=True)
plans = {}
for disease, tasks, sites in [('ASD',['asd'],{'UM_1','UM_2'}),
                             ('ADHD',['adhd'],{'OHSU'}),
                             ('SZ',['sz_cobre','sz_ucla'],{'SZ_UCLA'})]:
    rows = [x for task in tasks for x in json.loads((base/'task24_downstream/private'/(task+'.json')).read_text())]
    panel = [x for x in rows if x['site'] in sites]
    n = min(sum(x['y']==label for x in panel) for label in (0,1))
    def order(row):
        return hashlib.sha256(('meeting1124-s11|'+row['key']).encode()).digest()
    matched = {x['key'] for label in (0,1) for x in sorted([x for x in panel if x['y']==label],key=order)[:n]}
    records = sorted([(x['key'],x['y'],('development' if x['site'] not in sites else
                        'holdout_matched' if x['key'] in matched else 'holdout_remaining')) for x in rows])
    assert len({r[0] for r in records})==len(rows)
    encoded=json.dumps(records,ensure_ascii=False).encode()
    path=dest/(disease+'.draft.private.json')
    if path.exists():assert path.read_bytes()==encoded
    else:path.write_bytes(encoded)
    plans[disease]={k:dict(Counter(str(y) for _,y,r in records if r==k)) for k in ['development','holdout_matched','holdout_remaining']}
    # Second interpretation of the meeting: evaluate matched people and return
    # same-site surplus to development. This tests new people, not a new site.
    balanced=[(k,y,'test' if role=='holdout_matched' else 'development') for k,y,role in records]
    data=json.dumps(balanced,ensure_ascii=False).encode()
    alternative=dest/(disease+'.balanced_people.draft.private.json')
    if alternative.exists():assert alternative.read_bytes()==data
    else:alternative.write_bytes(data)
    plans[disease]['balanced_people_development']=dict(Counter(str(y) for _,y,r in balanced if r=='development'))
    plans[disease]['balanced_people_sha256']=hashlib.sha256(data).hexdigest()
    plans[disease]['sites']=sorted(sites)
    plans[disease]['manifest_sha256']=hashlib.sha256(encoded).hexdigest()
print(json.dumps(plans,indent=2))
