"""School-only Clean survey. Compare unsigned candidate series against the actual training FC."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,hashlib,json,re,sys,time
import numpy as np
from scipy.io import loadmat
D=Path(__file__).resolve().parent; T=D.parent/'task7-stable'; root=D.parents[1]
shared=Path('/data/data_repo/FC_dataset');sys.path.insert(0,str(T))
from v2_train import Clean
data=Clean();data.use_double_holdout('Clean',design=True);clean=set(data.train)
assert len(clean)==3717
def canon(k):
    ds,i=k.split('/',1)
    return ('ABIDE/'+str(int(i.removeprefix('sub-')))) if ds.startswith('ABIDE-') else k
source=defaultdict(list); source_dirs={}
def add(ds,atlas,folder,pattern,regex,n):
    source_dirs[ds+'/'+atlas]=str(folder)
    for p in sorted(folder.glob(pattern)):
        m=re.search(regex,p.name)
        if not m:continue
        i=m[1];i=str(int(i)) if ds in ('ABIDE-I','ADHD-200') else i
        k=ds+'/'+i
        if k in clean:source[k,atlas].append((p,n))
archive=root.parent/'experiments/cpac966_augmentation_20261022/timeseries.npz'
aal=np.load(archive,allow_pickle=False)
for key in aal.files:
    i=str(int(max(re.findall(r'\d{4,}',key),key=len)));who='ABIDE-I/'+i
    if who in clean:source[who,'AAL116'].append((archive/key,116))
restored=root/'abide_person_inventory_20261111/restored'
add('ABIDE-I','AAL116',restored,'*.1D',r'(\d+)\.1D',116)
source_dirs['ABIDE-I/AAL116']=str(archive)+' + '+str(restored)
# The shared AAL processing is a separate candidate when the registered source is missing.
for p in (shared/'ABIDE/fmri/processed_aal116').glob('*TS.npy'):
    m=re.search(r'_(\d+)_TS',p.name)
    if m:
        who='ABIDE-I/'+str(int(m[1]))
        if who in clean and (who,'AAL116') not in source:source[who,'AAL116'].append((p,116))
add('ABIDE-I','CC200',root/'wm_maps_subcortical_20261117/private/cc200','*.npy',r'_(\d+)\.npy',200)
for a,n,name in [('Power264',264,'Power'),('AAL116sphere',116,'AAL116'),('CC200sphere',200,'CC200')]:
    add('ADHD-200',a,shared/('ADHD-200/fmri/raw/Processed_ADHD_'+name),'*TS.npy',r'-(\d+)_session',n)
for ds,path,name in [('ADNI2','ADNI2/fmri/AAL-2.5mm/processed_ts','AAL116sphere'),('ADNI2','ADNI2/fmri/Power/processed_ts','Power264'),('SZ_UCLA','SZ_UCLA/processed_ts','Power264'),('SZ_UCLA','SZ_UCLA/processed_ts_aal116','AAL116sphere')]:
    add(ds,name,shared/path,'*TS.npy',r'(sub-[A-Za-z0-9]+)',264 if name=='Power264' else 116)
add('HCP-YA','AAL116-extra',shared/'HCP/fmri/ts_aal','*TS.npy',r'AAL_(\d+)_',116)
add('LEMON','iPA391',root/'intake_20261110/extracted/A07/data.zip_9fdd3614b3/data/iPA_391/ts','*.txt',r'(sub-\d+)',391)
add('OWN-A24','OWN-A24_AAL116',next((root/'intake_20261110/extracted/A24').rglob('ROISignals_data_processed_AAL')),'ROISignals_sub*.mat',r'(sub-\d+)',116)
add('MS-A12','MS-A12_AAL116',root/'task15_provenance_20261118/ms','*_1.csv',r'(p\d+)_',116)
for n in [268,368]:
    add('YaleNeuroConnect','Shen'+str(n),root/'task16_atlas_order_20261118/private',f'*shen{n}*timeseries.tsv',r'(sub-[^_]+)',n)
def load(p,n):
    if p.parent==archive:x=aal[p.name]
    elif p.suffix=='.mat':x=loadmat(p)['ROISignals']
    elif p.suffix=='.npy':x=np.load(p,allow_pickle=False)
    elif p.suffix=='.tsv':
        x=np.genfromtxt(p,delimiter='\t',skip_header=1)[:,1:]
        if x.shape[1]==n+1:x=x[:,:n] if not np.isfinite(x[:,-1]).any() else x[:,1:]
    else:x=np.loadtxt(p,delimiter=',' if p.suffix=='.csv' else None)
    assert x.ndim==2 and n in x.shape
    x=x if x.shape[1]==n else x.T
    assert x.shape[0]>=8 and np.isfinite(x).all()
    return x
def pearson(x):
    with np.errstate(invalid='ignore',divide='ignore'):return np.corrcoef(x.T)
export='--tv-cache' in sys.argv
cache=D.parent/'task10/series';index={}
if export:cache.mkdir(parents=True,exist_ok=True)
def keep_series(key,atlas,path,x):
    if not export:return
    mid=len(x)//2
    if min(x[:mid].std(0).min(),x[mid:].std(0).min())<=0:return
    name=hashlib.sha256((key+'/'+atlas+'/'+path.name).encode()).hexdigest()+'.npy'
    np.save(cache/name,x,allow_pickle=False)
    index.setdefault(key,{}).setdefault(atlas,[]).append(name)
stats=defaultdict(list);checked=defaultdict(set);passed=defaultdict(set);errors=Counter();bytes_all=0;bytes_matched=0
for k in sorted(clean):
    ds=k.split('/')[0];entries=[(a,v) for (who,a),v in source.items() if who==k]
    if not entries:continue
    ref=dict((a,x.numpy()) for a,x,_ in data.views(k)) if ds!='HCP-YA' else {}
    for a,files in entries:
        yale_runs={}
        if a not in ref and ds!='HCP-YA':continue
        for p,n in files:
            try:x=load(p,n)
            except (ValueError,AssertionError,OSError,IndexError) as exc:errors[ds+'/'+a+':'+type(exc).__name__]+=1;continue
            tag=ds+'/'+a;checked[tag].add(k);sz=x.nbytes if p.parent==archive else p.stat().st_size;bytes_all+=sz
            corr=pearson(x);ix=np.triu_indices(n,1);diff=None
            if a in ref and np.isfinite(corr[ix]).all():
                diff=float(np.max(np.abs(corr[ix]-ref[a][ix])))
                if diff<=1e-5:
                    passed[tag].add(k);bytes_matched+=sz;keep_series(k,a,p,x)
            stats[tag].append([len(x),diff,sz])
            if ds=='YaleNeuroConnect':yale_runs[p.name.replace('timeseries.tsv','matrix.tsv')]=(corr[ix],sz)
        if yale_runs:
            number=a.removeprefix('Shen')
            manifest=json.loads((root/f'task16_atlas_order_20261118/private/run_manifest_{number}.json').read_bytes())
            keep=[Path(f).name for f,status in manifest[k.split('/')[1]].items() if status=='included']
            if keep and all(f in yale_runs for f in keep):
                avg=np.mean([yale_runs[f][0] for f in keep],0)
                if np.isfinite(avg).all() and np.max(np.abs(avg-ref[a][ix]))<=1e-5 and k not in passed[tag]:
                    passed[tag].add(k);bytes_matched+=sum(yale_runs[f][1] for f in keep)
                    if export:
                        for f in keep:
                            path=files[0][0].parent/f.replace("matrix.tsv","timeseries.tsv")
                            keep_series(k,a,path,load(path,n))
def union(d,ds=None):return set().union(*(v for k,v in d.items() if ds is None or k.split('/')[0]==ds))
def summary():
    return dict(by_dataset={ds:dict(train=sum(k.startswith(ds+'/') for k in clean),ts=len(union(checked,ds)),match=len(union(passed,ds))) for ds in sorted(set(k.split('/')[0] for k in clean))},by_atlas={t:dict(people=len(checked[t]),matches=len(passed[t]),files=len(rows),T=[min(x[0] for x in rows),max(x[0] for x in rows)],median_max_error=float(np.median([x[1] for x in rows if x[1] is not None])) if any(x[1] is not None for x in rows) else None,dir=source_dirs[t]) for t,rows in stats.items()},n=len(union(checked)),matches=len(union(passed)),two_matched=sum(sum(k in v for v in passed.values())>=2 for k in clean),bytes_all=bytes_all,bytes_matched=bytes_matched,errors=dict(errors))
if export:
    receipt=dict(eligible=len(index),total=len(clean),views=sum(map(len,index.values())),runs=sum(len(v) for a in index.values() for v in a.values()),missing_by_dataset=dict(Counter(k.split('/')[0] for k in union(passed)-index.keys())))
    (cache.parent/'cache-check.json').write_text(json.dumps(receipt))
    assert set(index)==union(passed) and len(index)==1555,receipt
    tmp=cache.parent/'index.tmp';tmp.write_text(json.dumps(index,sort_keys=True));tmp.replace(cache.parent/'index.private.json')
else:(D/'series.json').write_text(json.dumps(summary(),indent=2))
