"""CPU inference with the task-33 native graph; single-scale intervention is inference-only."""
from pathlib import Path
import sys,os,hashlib
import numpy as np
import torch
import extract as origin
from extract import FC,PRIVATE,PUBLIC,read,digest,engine,configure_encoder,SelfPairReadout,cohort
R=FC/'runs/nov24'
sets={'Yeo7':['Yeo7_strict'],'Yeo17':['Yeo17_strict'],'CAB':['CAB12'],'S100':['Schaefer100'],'Tian':list(engine.TIAN),'S200':['Schaefer200'],'full':[]}
def loadnet(fam,seed,ep):
 if fam=='constant':p=FC/f'runs/task29/confirm/V4_{seed}/epoch_{ep:03}.pt'
 elif ep==20:p=origin.checkpoint(f'V4_{seed}')
 elif seed==11:p=R/f'ckpt/S2/epoch_{ep:03}.pt'
 else:p=FC/f'runs/task33/V4_{seed}/epoch_{ep:03}.pt'
 ck=torch.load(p,map_location='cpu',weights_only=False);c=ck['config']
 assert c['variant']=='V4' and c['seed']==seed and not c['shuffle_all'] and len(ck['history'])==ep
 assert bool(c.get('qk_norm'))==bool(c.get('cosine'))==(fam=='S2')
 m=engine.build_model(c)
 if fam=='S2':configure_encoder(m.encoder,qk_norm=True)
 m.load_state_dict(ck['model'],strict=True);return m.eval(),c,ck['history'][-1]
def netgraph(c,cell,fc,mk,xyz,scale):
 mats=[engine.membership(cell,s,s in sets[scale]) for s in c['scales']]
 return engine.prepare(fc,mk,xyz,mats,'M1')
@torch.inference_mode()
def infer(task,fam,seed,ep,scale,d):
 m,c,h=loadnet(fam,seed,ep);m.encoder.decoder=SelfPairReadout()
 _,rows,folds,views=cohort(FC/'data/coordinate_v2_task17/revision-6ibr87eg',PRIVATE,PUBLIC,task)
 fix=FC/'runs/task30_adhd_single';idx=read(fix/'private/index.json') if task=='adhd' else {}
 if idx:assert digest(fix/'private/index.json')==read(fix/'source.json')['index_sha256'] and len(idx)==114
 d.mkdir(exist_ok=True,parents=True)
 path=d/'x.npy'
 if path.exists():return
 arr=np.lib.format.open_memmap(d/'partial.npy',mode='w+',dtype='float32',shape=(len(rows),len(views[0][0])*512))
 for i,(fc,xyz,cell) in enumerate(views):
  if rows[i]['key'] in idx:
   rec=idx[rows[i]['key']];p=fix/'private'/rec['file'];assert digest(p)==rec['sha256'];fc=torch.from_numpy(np.load(p))
  g=netgraph(c,cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz,scale)
  arr[i]=m(g,torch.arange(len(fc)).expand(2,-1)).numpy().reshape(-1)
 arr.flush();del arr;(d/'partial.npy').replace(path)
@torch.inference_mode()
def recon(seed,scale):
 m,c,h=loadnet('S2',seed,20)
 _,val,cache,tables=engine.data();loss=[];hasher=hashlib.sha256()
 for a,b in zip(cache['validation'],cache['second'],strict=True):
  assert a['subject_key']==b['subject_key']
  pair=[]
  for v,w in zip(a['views'],b['views'],strict=True):
   assert v['atlas_id']==w['atlas_id']
   fc=v['fc'];mk=engine.stable.make_mask(a,v,'validation',0);hasher.update(mk.numpy().tobytes());ij=mk.triu(1).nonzero().T
   xyz=tables[a['subject_key'][0],len(fc)]['true']
   pred=m(netgraph(c,'HCP-Aging/'+engine.SIZES[len(fc)],fc,mk,xyz,scale),ij).double()
   pair.append([float((pred-z['fc'][tuple(ij)].double()).square().mean()) for z in (v,w)])
  loss.append(np.mean(pair,0))
 assert hasher.hexdigest()==engine.stable.CONTEXT['validation_mask_sha256']
 dh=np.load(engine.V1_BASE/'hcp_errors.private.npy')[:,:,0,:].mean(1)
 errs=[];dens=[];refs=read(Path('private/v2_baselines.private.json'));refs.update(read(engine.DATA/'new_baselines.private.json'))
 oldmask=engine.metrics22.masks()
 with np.load(engine.DATA/'new_masks.private.npz') as new:
  for r in val:
   e=[];den=[]
   for a,fc,xyz in engine.w.views(r,engine.DATA,set()):
    ds=r['dataset'];pid=r['id'];mask=torch.from_numpy(new[pid] if ds=='ADNI2' and a==engine.metrics22.ATLAS else oldmask[ds,pid,a]);ij=mask.triu(1).nonzero().T
    pred=m(netgraph(c,ds+'/'+a,fc,mask,xyz,scale),ij).double()
    e.append(float((pred-fc[tuple(ij)].double()).square().mean()));den.append(refs['|'.join([ds,pid,a])][0])
   errs.append(np.mean(e));dens.append(np.mean(den))
 assert len(loss)==72 and len(errs)==217
 def metric(x,b):
  x=np.asarray(x);b=np.asarray(b);ii=np.random.default_rng(11).integers(len(x),size=(10000,len(x)))
  return np.r_[100*(1-x.mean()/b.mean()),100*(1-x[ii].mean(1)/b[ii].mean(1))]
 z=np.stack([metric(np.array(loss)[:,i],dh[:,i]) for i in (0,1)]+[metric(errs,dens)])
 if scale=='full':np.testing.assert_allclose(z[:,0],[*h['hcp']['E'],h['v21']['all']['E']],atol=.002,rtol=0)
 p=R/'private/recon';p.mkdir(exist_ok=True);tmp=p/f'{scale}_{seed}.tmp.npy';np.save(tmp,z);tmp.replace(p/f'{scale}_{seed}.npy')
if __name__=='__main__':
 torch.set_num_threads(1)
 if sys.argv[1]=='recon':recon(int(sys.argv[2]),sys.argv[3])
 else:
  task,fam,seed,ep,scale,path=sys.argv[1:];infer(task,fam,int(seed),int(ep),scale,Path(path))
