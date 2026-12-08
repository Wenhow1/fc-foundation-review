"""Freeze approved site membership separately from FC quality-control admission."""
import csv, hashlib, json, os
from collections import Counter
from pathlib import Path
os.umask(0o077)
root=Path(__file__).resolve().parent
project=root.parent
dest=root/'split-bni-emc';dest.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def store(name,obj):
    p=dest/name
    data=(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode()
    if p.exists():assert p.read_bytes()==data
    else:
        tmp=p.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(p)
    return sha(p)

site={}
def add(person,s):
    key='ABIDE-II/'+str(int(person.removeprefix('sub-')))
    assert key not in site
    site[key]=s
with (project/'sealed1125/code/abide_ii_210.tsv').open() as f:
    for r in csv.DictReader(f,delimiter='\t'):add(r['participant_id'],r['site'])
for r in load(project/'task28_expansion/private/inventory.json'):
    if r['dataset']=='ABIDE-II':add(r['person'],r['site'])
test_sites={'BNI_1','EMC_1'}
dev=sorted(k for k,s in site.items() if s not in test_sites)
test=sorted(set(site)-set(dev))
assert (len(site),len(dev),len(test))==(896,784,112)
assert len({site[k] for k in dev})==12
validation=load(root/'validation.json')
heads=load(root/'head-development.json')
sites=load(root/'site-tests.json')
assert len(heads['asd'])==757 and len(sites['asd'])==160
heads['asd']+=dev
sites['asd'] += [dict(key=k,site=site[k],balanced=True) for k in test]
base_external={v['key'] for rs in sites.values() for v in rs}
def canonical(key):
    ds,sid=key.split('/',1)
    return ('ABIDE',str(int(sid.removeprefix('sub-')))) if ds in ('ABIDE-I','ABIDE-II') else (ds,sid)
external={canonical(k) for k in base_external}
assert not external.intersection(canonical(k) for keys in heads.values() for k in keys)
files={}
for name,n in [('Clean',4501),('Clean+ABCD',13593)]:
    p=root/(name+'.json')
    manifest=load(p)
    manifest['parent_sha256']=sha(p)
    manifest.update(version='task6-bni-emc-v2',admission='site assignment frozen; requires approved FC and QC',people=manifest['people']+dev)
    keys={canonical(k) for k in manifest['people']}
    assert len(keys)==n and not keys.intersection(external) and not keys.intersection(map(canonical,validation))
    files[name+'.json']=store(name+'.json',manifest)
files['asd-development.json']=store('asd-development.json',heads)
files['site-tests.json']=store('site-tests.json',sites)
files['abide2-site.json']=store('abide2-site.json',site)
summary=dict(version='task6-bni-emc-v2',stage='site assignment before FC QC',clean_candidates=4501,clean_abcd_candidates=13593,
    shared_validation=len(validation),asd_development=len(heads['asd']),asd_external=len(sites['asd']),
    abide2_development=len(dev),abide2_external=len(test),abide2_counts=dict(Counter(site.values())),test_sites=sorted(test_sites),sha256=files)
print(json.dumps(summary,indent=2))
