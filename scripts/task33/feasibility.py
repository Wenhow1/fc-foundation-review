"""Count repeat acquisitions from source metadata for signed v2.1 training IDs only."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json,re
root=Path('/data2/project-user/neurostorm_2d/fc_foundation')
shared=Path('/data/data_repo/FC_dataset')
read=lambda p:json.loads(p.read_text())
idx=read(root/'task21_scale/v21/index.private.json')
train=defaultdict(set)
for r in idx:
 if r['split']=='train':train[r['dataset']].add(r['id'])
assert sum(map(len,train.values()))==4113
pairs={tuple(r['key']) for r in read(root/'line_a_20261116/pairs.private.json')}
yale=[read(root/f'task16_atlas_order_20261118/private/run_manifest_{n}.json') for n in (268,368)]
sources=list(csv.DictReader((root/'coordinate_v2_task17/current/views.private.tsv').open(),delimiter='\t'))
paths={(r['dataset'],r['person_id'],r['atlas']):Path(r['path']) for r in sources if r['split']=='train'}
def runs(p,pat):return [f for f in p.glob(pat) if f.is_file() and f.stat().st_size]
out=[]
for ds,ids in sorted(train.items()):
 count=Counter();atl=Counter()
 for i in ids:
  raw=ready=ts=0
  if ds.startswith('HCP'):
   ready=2 if ('A01' if ds=='HCP-YA' else 'A02',i) in pairs else 1
   if ready>=2:atl['HCP 五图谱']+=1
  elif ds=='YaleNeuroConnect':
   sets=[{re.search('run-(\\d+)',p)[1] for p,s in t.get(i,{}).items() if s=='included'} for t in yale]
   for n,z in zip((268,368),sets):atl['Shen'+str(n)]+=int(len(z)>=2)
   ready=len(set.union(*sets));count['both_atlases']+=int(len(set.intersection(*sets))>=2)
  elif ds=='MS-A12':
   ready=len(runs(shared/'individual_standard/A12/source/p2kj7/FC',i+'_*.csv'))
   if ready>=2:atl['MS-A12_AAL116']+=1
  elif ds=='ADHD-200':
   for a in ('AAL116sphere','CC200sphere','Power264'):
    p=paths.get((ds,i,a))
    if not p:continue
    files=runs(shared/'ADHD-200/fmri/raw'/('Processed_ADHD_'+{'AAL116sphere':'AAL116','CC200sphere':'CC200','Power264':'Power'}[a]),'*'+i.zfill(7)+'_session_*_rest_*_TS.npy')
    ts=max(ts,len(files));atl[a+' 两次时序']+=int(len(files)>=2)
    if a=='Power264':
     alias=p.name.split('_session')[0];assert 'NYU' not in alias; mats=runs(shared/'ADHD-200/fmri/processed_corr_mat',alias+'_session_*_rest_*_power.npy')
     ready=len(mats);atl['Power264 两次 FC']+=int(ready>=2)
  elif ds in ('ADNI2','COBRE','SZ_UCLA'):
   b=shared/ds/('raw-bids/ADNI_all' if ds=='ADNI2' else 'bids')/i
   raw=len(runs(b,'**/*task-rest*_bold.nii*'))
  if max(raw,ready,ts)>=2:count['any']+=1
  if ready>=2:count['fc']+=1
  if ts>=2:count['ts']+=1
  if raw>=2 and ready<2:count['raw_needs_work']+=1;count['extra_scans']+=raw-1
 out.append(dict(dataset=ds,train=len(ids),**dict(count),atlas=dict(atl)))
p=root/'school_move_3132/runs/task33/analysis/feasibility.json';p.write_text(json.dumps(out,indent=2,ensure_ascii=False))
