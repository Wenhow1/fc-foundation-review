"""Package registered development time series on the school server. Keep identities on servers."""
import hashlib,json,re,sys,tarfile
from pathlib import Path
d=Path(__file__).resolve().parent
wanted=json.load(sys.stdin)
lib=Path('/data/data_repo/FC_dataset')
project=Path('/data2/project-user/neurostorm_2d/fc_foundation')
patterns=[('SZ_UCLA','Power264',lib/'SZ_UCLA/processed_ts','*TS.npy',r'(sub-[A-Za-z0-9]+)'),
 ('ADHD-200','Power264',lib/'ADHD-200/fmri/raw/Processed_ADHD_Power','*TS.npy',r'-(\d+)_session'),
 ('ABIDE-I','AAL116',lib/'ABIDE/processed_aal116','*TS.npy',r'_(\d+)_TS'),
 ('ABIDE-I','CC200',project/'wm_maps_subcortical_20261117/private/cc200','*.npy',r'_(\d+)\.npy')]
def canon(s):return s.removeprefix('sub-').lstrip('0') or '0'
sources={};catalog={}
for ds,atlas,folder,pat,regex in patterns:
    byid={canon(k.split('/',1)[1]):k for k in wanted if k.startswith(ds+'/')}
    for p in sorted(folder.glob(pat)):
        m=re.search(regex,p.name);k=byid.get(canon(m[1])) if m else None
        if not k:continue
        name=hashlib.sha256((k+atlas+p.name).encode()).hexdigest()+'.npy'
        catalog[name]=p
        sources.setdefault(k,{}).setdefault(atlas,[]).append('/root/autodl-tmp/fc/runs/task9/tg0-lw/series/'+name)
(d/'sources.private.json').write_text(json.dumps(sources))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
    tar.add(d/'sources.private.json',arcname='tg0-lw/sources.private.json')
    for name,p in catalog.items():tar.add(p,arcname='tg0-lw/series/'+name)
    for t in ('asd','ucla'):
        for k in range(5):
            p=project/'task6/task9/tangent'/t/f'fold{k}.private.json'
            if p.is_file():tar.add(p,arcname='tangent/'+t+'/'+p.name)
