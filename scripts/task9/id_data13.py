"""School CPU audit. Record day evidence and require a common acquisition for positive C."""
from pathlib import Path
import re,csv,json,hashlib,itertools,collections
import numpy as np
D=Path(__file__).resolve().parent
T=D.parent/'task7-stable';root=D.parents[1];lib=Path('/data/data_repo/FC_dataset')
read=lambda p:json.loads(p.read_bytes())
# Reuse the signed training, repeated-run and exclusion ledgers; omit the 20-person perturbation test.
source=(D.parent/'task10a/repeats.py').read_text()
ctx={'__file__':str(D.parent/'task10a/repeats.py')}
src=source[:source.index('union=set.union')]
exec(src,ctx)
train=ctx['train'];ledgers=ctx['ledgers'];canon=ctx['canon'];pools=ctx['pools']
idx=read(D.parent/'task10/index.private.json')
days=collections.defaultdict(set);lr=collections.defaultdict(set);sessions=lib/'HCP/meta/sessionSummaryCSV_1200Release'
for k in train:
    ds,who=k.split('/')
    if ds!='HCP-YA':continue
    p=sessions/(who+'.csv')
    if not p.is_file():continue
    rows=[r for r in csv.DictReader(p.open()) if r['Scan Type']=='rfMRI' and r['Scan Complete']=='Y']
    if k in pools['native_FC_pair'] and any(a['Session Day']!=b['Session Day'] and 'REST1' in a['Scan Description'] and 'REST2' in b['Scan Description'] for a,b in itertools.product(rows,repeat=2)):days[ds].add(k)
    if k in pools['extra_AAL_LR_RL'] and any(a['Session Day']==b['Session Day'] and a['Scan Description']=='rfMRI_REST1_LR' and b['Scan Description']=='rfMRI_REST1_RL' for a,b in itertools.product(rows,repeat=2)):lr[ds].add(k)
# Match source-derived cache names so that two equal-length unrelated runs cannot qualify.
ctx2={'__file__':str(D.parent/'task10a/timeseries.py')}
exec((D.parent/'task10a/timeseries.py').read_text().split('def load(p,n):')[0],ctx2)
match=collections.defaultdict(lambda:collections.defaultdict(dict))
for (k,atlas),entries in ctx2['source'].items():
    for p,n in entries:
        f=hashlib.sha256((k+'/'+atlas+'/'+p.name).encode()).hexdigest()+'.npy'
        if f not in idx.get(k,{}).get(atlas,[]):continue
        token=re.search(r'session[_-]?(\d+).*?rest[_-]?(\d+)',p.name,re.I) or re.search(r'(task-[^_]+).*?(run-\d+)',p.name)
        if token:run=token.groups()
        elif 'ABIDE-I/' in k and len(entries)==1:run=('single_ABIDE_rest',)
        elif 'SZ_UCLA/' in k and len(entries)==1 and len(list((lib/'SZ_UCLA/bids'/k.split('/')[1]).glob('**/*task-rest*_bold.nii*')))==1:run=('single_UCLA_rest',)
        else:continue
        arr=np.load(D.parent/'task10/series'/f,mmap_mode='r');match[k][(run,len(arr))][atlas]=f
pairs={k:[v for v in vals.values() if len(v)>=2] for k,vals in match.items()}
pairs={k:v for k,v in pairs.items() if v}
native=pools['native_FC_pair']|pools['native_TS_pair']|pools['longitudinal_FC']
ids=set(pairs)|native
overlap={k:len(set(map(canon,v))&set(map(canon,ids))) for k,v in ledgers.items()}
assert ids<=train and all(v==0 for v in overlap.values())
sites=read(T/'sites.private.json');site_atlas=collections.Counter()
data=ctx2['data']
for k in train:
    for a in data.rows[k]['atlases']:site_atlas[(sites.get(k,'unknown:'+k.split('/')[0]),a)]+=1
out=dict(n_train=len(train),actual_two_atlas_time_series=sum(len(v)>=2 for v in idx.values()),positive_C=len(pairs),positive_C_by_dataset=dict(collections.Counter(k.split('/')[0] for k in pairs)),native_repeat=len(native),positive_union=len(ids),exclusions=overlap,
 site_atlas=[dict(site=s,atlas=a,n=n) for (s,a),n in sorted(site_atlas.items())],
 by_dataset={ds:dict(native_repeat=sum(k.startswith(ds+'/') for k in native),verified_different_days=len(days[ds]),verified_same_day_LR_RL=len(lr[ds]),other_or_date_unverified=len({k for k in native if k.startswith(ds+'/')}-days[ds]-lr[ds])) for ds in sorted({k.split('/')[0] for k in train})})
(D/'positive_C.private.json').write_text(json.dumps(pairs))
(D/'data-summary.json').write_text(json.dumps(out))
