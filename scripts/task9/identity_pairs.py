"""Build lossless float32 upper triangles for registered training rescans on school CPU."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,hashlib,json,re
import numpy as np
D=Path(__file__).resolve().parent;root=D.parents[1];lib=Path('/data/data_repo/FC_dataset')
ctx={'__file__':str(D.parent/'task10a/repeats.py')}
src=(D.parent/'task10a/repeats.py').read_text()
exec(src[:src.index('union=set.union')],ctx)
pool=ctx['pools'];train=ctx['train'];canon=ctx['canon']
ids=pool['native_FC_pair']|pool['native_TS_pair']|pool['longitudinal_FC']
assert len(ids)==1994 and ids<=train and all(not set(map(canon,ids))&set(map(canon,v)) for v in ctx['ledgers'].values())
pairrows={('HCP-YA' if r['key'][0]=='A01' else 'HCP-Aging')+'/'+r['key'][1]:r['views'] for r in json.loads((root/'line_a_20261116/pairs.private.json').read_bytes()) if r['key'][0] in ('A01','A02')}
store=D/'repeat';store.mkdir(exist_ok=True)
index={};counts=Counter();errors=Counter()
for k in sorted(ids):
    ds,who=k.split('/');arrs={}
    name=hashlib.sha256(k.encode()).hexdigest()+'.npz'
    if (store/name).exists() and ds!='YaleNeuroConnect':
        with np.load(store/name) as saved:
            assert all(any(key.startswith(str(b)+'_') for key in saved.files) for b in (0,1))
        index[k]=name;counts[ds]+=1;continue
    packs=[{},{}]
    if k in pairrows:
        for tag,p,q,*_ in pairrows[k]:
            atlas='BN246' if 'BN_Atlas' in tag else 'Glasser379' if 'Glasser' in tag else 'Gordon349' if 'Gordon' in tag else 'Schaefer416' if '400Parcels' in tag else 'Schaefer116'
            for b,fn in enumerate((p,q)):packs[b][atlas]=Path(fn)
    elif ds=='YaleNeuroConnect':
        runs=defaultdict(dict)
        for n,m in zip((268,368),ctx['yale']):
            for path,status in m.get(who,{}).items():
                if status!='included':continue
                run=re.search(r'run-(\d+)',path).group(1)
                p=Path(path)
                if not p.is_file():p=root/'task16_atlas_order_20261118/private'/p.name
                if p.is_file():runs[run]['Shen'+str(n)]=p
        if len(runs)>=2:packs=[runs[r] for r in sorted(runs)[:2]]
    elif ds=='MS-A12':
        paths=sorted((lib/'individual_standard/A12/source/p2kj7/FC').glob(who+'_*.csv'))
        packs=[{'MS-A12_AAL116':p} for p in paths[:2]]
    elif ds=='ADHD-200':
        paths=sorted((lib/'ADHD-200/fmri/processed_corr_mat').glob(ctx['power'][k]+'_session_*_rest_*_power.npy'))
        packs=[{'Power264':p} for p in paths[:2]]
    if len(packs)!=2:errors[ds]+=1;continue
    for b,vals in enumerate(packs):
        for atlas,path in vals.items():
            if path.suffix=='.npy':x=np.load(path,allow_pickle=False)
            elif path.suffix=='.tsv':
                x=np.genfromtxt(path,delimiter='\t')
                # Yale run manifests identify connectivity TSVs; strip table labels if present.
                while x.ndim==2 and not np.isfinite(x[0]).all() and x.shape[0]>int(atlas[4:]):x=x[1:]
                if x.shape[1]==int(atlas[4:])+1:x=x[:,:-1] if not np.isfinite(x[:,-1]).any() else x[:,1:]
                x=np.tanh(x)  # Yale bis matrices are stored as Fisher z.
            else:x=np.loadtxt(path,delimiter=',' if path.suffix=='.csv' else None)
            n=int(re.search(r'(\d+)$',atlas)[1])
            if x.shape!=(n,n) or not np.isfinite(x).all():continue
            x=np.clip((x+x.T)*.5,-1,1);arrs[str(b)+'_'+atlas]=x[np.triu_indices(n,1)].astype('float32')
    if not all(any(key.startswith(str(b)+'_') for key in arrs) for b in (0,1)):errors[ds]+=1;continue
    name=hashlib.sha256(k.encode()).hexdigest()+'.npz'
    np.savez_compressed(store/name,**arrs);index[k]=name;counts[ds]+=1
(D/'repeat.private.json').write_text(json.dumps(index))
(D/'repeat-ready.json').write_text(json.dumps(dict(expected=len(ids),exported=len(index),by_dataset=counts,missing=errors)))
