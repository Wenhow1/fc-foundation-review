from variation import *
import csv
def run(task,seed):
 m,c,_=loadnet('S2',seed,20);m.encoder.decoder=SelfPairReadout()
 spec,rows,folds,_=cohort(FC/'data/coordinate_v2_task17/revision-6ibr87eg',PRIVATE,PUBLIC,task)
 from cohorts import read_index
 root=FC/'data/coordinate_v2_task17/revision-6ibr87eg'
 entries={e['dataset']+'/'+e['id']:e for e in read_index(root)}
 extra={}
 if task=='asd':
  for a in ('Power264','Glasser360'):
   source=R/'extra';meta=read(source/(a+'.json'));p=source/(a+'.npy')
   assert meta['roster_sha256']==spec['roster_sha256'] and digest(p)==meta['sha256']
   extra[a]=(meta['rows'],np.load(p,mmap_mode='r'))
 smoke=os.environ.get('B4_SMOKE')=='1'
 names=['AAL116','CC200','Power264','Glasser360'] if task=='asd' else ['Power264','AAL116sphere']
 for a in names:
  dest=R/'private/B4'/task/a/str(seed);dest.mkdir(exist_ok=True,parents=True)
  if (dest/'done.json').exists():continue
  loaded=[];ids=[]
  for i,row in enumerate(rows):
   k=row['key'];e=entries[k];cell=row['ds']+'/'+a
   if a not in e['atlases'] and (a not in extra or k not in extra[a][0]):continue
   p=root/e['cache'];assert digest(p)==e['sha256']
   with np.load(p) as z:
    if a in e['atlases']:
     fc=z['fc_'+a];xyz=z['xyz_'+a];assert z['valid_'+a].all()
     mats=[engine.membership(cell,s,False) for s in c['scales']]
    else:
     look,bank=extra[a];j=look[k]
     geom=R/'spatial'/(a+'.npz')
     if not geom.exists():raise FileNotFoundError(geom)
     with np.load(geom) as gg:
      valid=gg['valid'];mats=[torch.from_numpy(gg[s][valid].copy()) for s in c['scales']]
     xyz=np.array([[r[q+'_mm'] for q in 'xyz'] for r in csv.DictReader((FC/'data/task18_preflight_673aac7/abide_coordinates'/f'ABIDE_{a}.tsv').open(),delimiter='\t')],dtype='f')[valid]
     fc=bank[j][np.ix_(valid,valid)].copy()
   x=torch.from_numpy(fc);coords=torch.from_numpy(xyz);W=torch.cat([mats[c['scales'].index(s)] for s in ('Schaefer100','TianS1')],1);W=W/W.sum(0).clamp(min=1e-12)
   g=engine.prepare(x,torch.zeros_like(x,dtype=torch.bool),coords,mats,'M1')
   with torch.inference_mode():h=m(g,torch.arange(len(x)).expand(2,-1)).reshape(len(x),512)
   loaded.append((h.flatten().numpy(),(W.T@h).flatten().numpy(),fc[np.triu_indices(len(fc),1)],(W.T@x@W).flatten().numpy()));ids.append(i)
   if smoke:break
  assert ids,a
  if smoke:
   print('verified',task,a,len(x),flush=True);continue
  for j,n in enumerate(('native','common','rawnative','rawcommon')):
   if seed==11 or j<2:np.save(dest/(n+'.npy'),np.stack([v[j] for v in loaded]))
  engine.dump(dest/'done.json',dict(ids=ids))
if __name__=='__main__':
 torch.set_num_threads(1);run(sys.argv[1],int(sys.argv[2]))
