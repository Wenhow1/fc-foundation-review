"""Bind extra views to the unique C-PAC acquisition; keep matrices on servers."""
from pathlib import Path
import numpy as np
import csv,json,gzip,hashlib,os
from collections import Counter
B=Path('/data2/project-user/neurostorm_2d/fc_foundation');AB=Path('/data/data_repo/FC_dataset/ABIDE/fmri')
D=B/'nov24/extra';D.mkdir(exist_ok=True)
def csvrows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
roster=B/'task24_downstream/private/asd.json'
freeze=json.loads((B/'task24_downstream/splits/freeze.json').read_bytes())['asd'];assert hashlib.sha256(roster.read_bytes()).hexdigest()==freeze['roster_sha256']
keys={r['key'] for r in json.loads(roster.read_bytes())}
inv=B/'abide_person_inventory_20261111';meta={str(int(r['SUB_ID'])):r['FILE_ID'] for r in csvrows(inv/'people.private.csv') if 'ABIDE-I/'+str(int(r['SUB_ID'])) in keys}
with gzip.open(inv/'history.csv.gz','rt',encoding='utf-8-sig') as f:
 hist={str(int(r['subject_id'])):(r['file_id'],int(float(r['frames']))) for r in csv.DictReader(f) if r['pipeline']=='cpac' and r['strategy']=='filt_noglobal' and 'ABIDE-I/'+str(int(r['subject_id'])) in keys}
index=csvrows(inv/'usable_views.private.csv')
for atlas,slug,folder,tsfolder,n in [('Glasser360','glasser','processed_corr_mat_combined_glasser','processed_ts_glasser',360),('Power264','power','processed_corr_mat_combined','processed_ts',264)]:
 store={};why=Counter();mat=[]
 for row in index:
  pid=str(int(row['SUB_ID']))
  if pid not in meta or row['atlas']!=atlas:continue
  assert row['source']=='shared' and row['format']=='Pearson r'
  fid=meta[pid];p=Path(row['path']);assert p==AB/folder/(fid+'_'+slug+'.npy')
  tsfile=AB/tsfolder/(fid+'_'+slug+'_TS.npy')
  if not tsfile.exists():why['missing_timeseries']+=1;continue
  ts=np.load(tsfile,allow_pickle=False);x=np.load(p,allow_pickle=False);usable=np.ones(n,bool)
  if atlas=='Power264':usable[[4,9]]=False
  if hist[pid][0]!=fid or ts.shape!=(n,hist[pid][1]):why['unmatched_acquisition_or_frame_count']+=1;continue
  edges=np.triu_indices(usable.sum(),1);y=x[np.ix_(usable,usable)]
  r=np.corrcoef(ts[usable])
  if not np.isfinite(y).all() or not np.allclose(y[edges],r[edges],atol=2e-5,rtol=0):why['FC_replay_failed']+=1;continue
  key='ABIDE-I/'+pid;assert key not in store;store[key]=len(mat);mat.append(x.astype('f'))
 assert len(mat)>0
 np.save(D/(atlas+'.npy'),np.stack(mat))
 (D/(atlas+'.json')).write_text(json.dumps(dict(rows=store,exclusions=why,roster_sha256=freeze['roster_sha256'],sha256=hashlib.sha256((D/(atlas+'.npy')).read_bytes()).hexdigest())))
 print(atlas,len(mat),dict(why),flush=True)
