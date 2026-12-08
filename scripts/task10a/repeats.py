"""Use only signed training people. External and evaluation ledgers supply identities only."""
from pathlib import Path
from collections import defaultdict,Counter
import re,csv,json,hashlib,time
import numpy as np
D=Path(__file__).resolve().parent;root=D.parents[1];T=D.parent/'task7-stable'
lib=Path('/data/data_repo/FC_dataset')
def read(p):return json.loads(p.read_bytes())
def canon(k):
    ds,i=k.split('/',1)
    return ('ABIDE/'+str(int(i.removeprefix('sub-')))) if ds.startswith('ABIDE-') else k
roster=T/'split-design/Clean.json';assert hashlib.sha256(roster.read_bytes()).hexdigest()=='26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331'
train=set(read(roster)['people']);hc=read(root/'stage1_scale_20261111/run/split.private.json')
pairs={tuple(v['key']) for v in read(root/'line_a_20261116/pairs.private.json')}
yale=[read(root/f'task16_atlas_order_20261118/private/run_manifest_{n}.json') for n in (268,368)]
with (root/'coordinate_v2_task17/current/views.private.tsv').open() as f:
    power={r['dataset']+'/'+r['person_id']:Path(r['path']).name.split('_session')[0] for r in csv.DictReader(f,delimiter='\t') if r['dataset']=='ADHD-200' and r['atlas']=='Power264'}
pools=defaultdict(set);atl=Counter();available={}
def record(name,k):pools[name].add(k)
for k in sorted(train):
    ds,i=k.split('/',1)
    if ds.startswith('HCP'):
        if ('A01' if ds=='HCP-YA' else 'A02',i) in pairs:record('native_FC_pair',k)
        if ds=='HCP-YA':
            files=sorted((lib/'HCP/fmri/ts_aal').glob('AAL_'+i+'_rfMRI_*_TS.npy'))
            views={re.search(r'(REST[12]_[LR]{2})',p.name)[1]:p for p in files if re.search(r'(REST[12]_[LR]{2})',p.name)}
            if len(views)>=2:record('extra_AAL_run_pair',k)
            if {'REST1_RL','REST1_LR'}<=views.keys():record('extra_AAL_LR_RL',k)
            if {'REST1_LR','REST2_LR'}<=views.keys():record('extra_AAL_REST1_REST2_LR',k);available[k]=views
    elif ds=='YaleNeuroConnect':
        for n,y in zip((268,368),yale):
            if len({re.search(r'run-(\d+)',p)[1] for p,v in y.get(i,{}).items() if v=='included'})>=2:atl[f'Yale_Shen{n}']+=1;record('native_FC_pair',k)
    elif ds=='MS-A12':
        if len(list((lib/'individual_standard/A12/source/p2kj7/FC').glob(i+'_*.csv')))>=2:record('longitudinal_FC',k)
    elif ds=='ADHD-200':
        for a in ('Power','CC200','AAL116'):
            files=(lib/f'ADHD-200/fmri/raw/Processed_ADHD_{a}').glob('*-'+i.zfill(7)+'_session_*_rest_*_TS.npy')
            visits={re.search(r'(session_\d+_rest_\d+)',p.name)[1] for p in files}
            if len(visits)>=2:atl['ADHD_'+a]+=1;record('native_TS_pair',k)
        mats=(lib/'ADHD-200/fmri/processed_corr_mat').glob(power[k]+'_session_*_rest_*_power.npy')
        if len({re.search(r'(session_\d+_rest_\d+)',p.name)[1] for p in mats})>=2:record('native_FC_pair',k)
    elif ds in ('ADNI2','SZ_UCLA'):
        b=(lib/'ADNI2/raw-bids/ADNI_all' if ds=='ADNI2' else lib/'SZ_UCLA/bids')/i
        if len(list(b.glob('**/*task-rest*_bold.nii*')))>=2:record('raw_repeat_only',k)
ledgers={'val191':read(T/'private/validation.json'),'rest72':['HCP-Aging/'+i for ds,i in hc['validation']],'external_hcp73':['HCP-Aging/'+i for ds,i in hc['test']]}
for t,rows in read(D.parent/'split-bni-emc/site-tests.json').items():ledgers['external_'+t]=[r['key'] for r in rows]
for f,ds in [('abide_ii_210','ABIDE-II'),('adhd_200_216','ADHD-200')]:
    with (root/'sealed1125/code'/(f+'.tsv')).open() as h:ledgers[f]=[ds+'/'+str(int(r['participant_id'].replace('sub-',''))) for r in csv.DictReader(h,delimiter='\t')]
union=set.union(*pools.values());inter={k:dict(n=len(v),overlap=len(set(map(canon,v))&set(map(canon,union)))) for k,v in ledgers.items()};assert not any(v['overlap'] for v in inter.values())
stats=[];rng=np.random.default_rng(11);t0=time.perf_counter();times=[];rawbytes=0
for k in sorted(available,key=lambda k:hashlib.sha256(('task10a/11/'+k).encode()).hexdigest()):
    v=available[k];x=np.load(v['REST1_LR']).T;xr=np.load(v['REST2_LR']).T
    if min(len(x),len(xr))<20 or not np.isfinite(x).all() or not np.isfinite(xr).all() or min(x.std(0).min(),xr.std(0).min())<=0:continue
    ix=np.triu_indices(x.shape[1],1)
    def fc(x):return np.corrcoef(x.T)[ix]
    full=fc(x);begin=time.perf_counter();pseudo=fc(x[np.sort(rng.choice(len(x),round(.85*len(x)),replace=False))]);times.append(time.perf_counter()-begin)
    h1=fc(x[:len(x)//2]);h2=fc(x[len(x)//2:]);rep=fc(xr)
    corr=lambda a,b:float(np.corrcoef(a,b)[0,1])
    expected=np.load(lib/'HCP/fmri/corr_mat_aal'/v['REST1_LR'].name.replace('_TS.npy','.npy'))[ix]
    stats.append([corr(z,full) for z in (pseudo,h1,h2,rep)]+[corr(h1,h2),float(np.max(abs(expected-full)))])
    rawbytes+=v['REST1_LR'].stat().st_size
    if len(stats)==20:break
arr=np.array(stats);assert len(arr)==20 and np.isfinite(arr).all()
out=dict(repeat_by_dataset={ds:{n:sum(k.startswith(ds+'/') for k in v) for n,v in pools.items()} for ds in sorted(set(k.split('/')[0] for k in train))},unique_any=len(union),unique_native=len(pools['native_FC_pair']|pools['native_TS_pair']|pools['longitudinal_FC']),intersection=inter,atlas_counts=dict(atl),pseudo=dict(n=20,cols=['85pct_full','first_full','second_full','REST2LR_full','first_second','max_abs_vs_legacy_fc'],mean=arr.mean(0).tolist(),median=np.median(arr,axis=0).tolist(),min=arr.min(0).tolist(),max=arr.max(0).tolist(),pearson_s_ms=np.median(times)*1000,bytes=rawbytes,wall_s=time.perf_counter()-t0))
(D/'repeats.json').write_text(json.dumps(out,indent=2))
