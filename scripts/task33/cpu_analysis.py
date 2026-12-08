"""School CPU only. Use v2.1 signed rows and original development scans."""
from collections import defaultdict
from pathlib import Path
import itertools,json,sys
import numpy as np
from scipy.linalg import solve
from runner import e,views,mapping,quadrant,make,support,config
import torch
D=e.FC;out=D/'runs/task33/analysis';out.mkdir(exist_ok=True,parents=True)
def save(name,result):e.dump(out/(name+'.json'),result)
def scans(r):return {'HCP-Aging/'+e.SIZES[len(v['fc'])]:(v['fc'].numpy(),None) for v in r['views']}
def hidden():
 sys.path.insert(0,str(D/"ops/fusion31c"))
 from train_c import build
 tr,val,cache,tables=e.data()
 from runner import mean_file
 mu=mean_file(tr);d=D/'runs/task31c/F0c';model=build(config('C0'),'F0c')
 ck=torch.load(d/'epoch_010.pt',weights_only=False,map_location='cpu')
 model.load_state_dict(ck['model']);model.eval();parts=defaultdict(lambda:np.zeros(3));replay=[]
 with torch.no_grad():
  for r,s in zip(cache['validation'],cache['second']):
   own=scans(r);target=scans(s);q=quadrant(*r['subject_key'],'fixed')
   own={c:(x,tables[r['subject_key'][0],len(x)]['true'].numpy()) for c,(x,_) in own.items()}
   person=[]
   for c in sorted(own):
    g,ix=make(c,own,own,q,'F0');pred=model(g,ix).double().numpy()
    ix=tuple(ix.numpy());y=target[c][0][ix];base=mu[c][ix];ok=np.isfinite(y)&np.isfinite(base)&np.isfinite(own[c][0][ix])
    err=(pred-y)**2;den=(base-y)**2;person.append([err[ok].mean(),den[ok].mean()])
    bits=np.array(support[c],bool);inside=(bits.sum(1)==1)&bits[:,q];count=inside[ix[0]].astype(int)+inside[ix[1]]
    assert np.all(count[ok]>=1)
    for n in (1,2):
     mask=ok&(count==n);parts[n]+=[mask.sum(),err[mask].sum(),den[mask].sum()]
   replay.append(person)
 v=np.mean(replay,axis=(0,1));score=100*(1-v[0]/v[1]);assert abs(score-ck['history'][-1]['REST'][1])<.01
 save('hidden',dict(epoch=10,replay_REST2=score,by_number_interior={k:dict(edges=int(n),MSE=x/n,baseline_MSE=y/n,E=100*(1-x/y),share_squared_error=x/sum(z[1] for z in parts.values())) for k,(n,x,y) in parts.items()}))
def translate():
 tr,val,cache,_=e.data();seen=set()
 pairfile=D/'data/line_a_20261116/pairs.private.json'
 pairs={tuple(r['key']):r['views'] for r in json.loads(pairfile.read_text())}
 results=[]
 for ds in ['ABIDE-I','ADHD-200','COBRE','SZ_UCLA','ADNI2','YaleNeuroConnect','HCP-Aging','HCP-YA']:
  if len(sys.argv)>2 and ds not in sys.argv[2:]:continue
  later={}
  def matched(r):
   if ds not in ('YaleNeuroConnect','ADHD-200'):return {k:v[0] for k,v in views(r,seen).items()}
   import re,csv
   pid=r['id'];per={}
   if ds=='YaleNeuroConnect':
    for n in (268,368):
     src=D/f'data/task16_atlas_order_20261118/private/run_manifest_{n}.json'
     for path,state in e.read(src).get(pid,{}).items():
      if state=='included':
       key=re.search(r'run-(\d+)',path)[1];x=np.tanh(np.loadtxt(path));np.fill_diagonal(x,1)
       per.setdefault(key,{})[ds+'/Shen'+str(n)]=x.astype(np.float32)
   else:
    base=Path('/data/data_repo/FC_dataset/ADHD-200/fmri/raw')
    for a,n in [('AAL116sphere','AAL116'),('CC200sphere','CC200'),('Power264','Power')]:
     if a not in r['atlases']:continue
     for path in (base/('Processed_ADHD_'+n)).glob('*'+pid.zfill(7)+'_session_*_rest_*_power_TS.npy'):
      assert 'NYU' not in str(path);key=re.search(r'session_\d+_rest_\d+',path.name)[0];x=np.load(path)
      with np.errstate(invalid='ignore',divide='ignore'):fc=np.corrcoef(x)
      per.setdefault(key,{})[ds+'/'+a]=fc.astype(np.float32)
   keys=sorted(per)
   if len(keys)>1 and r['split']=='validation':later[pid]=per[keys[1]]
   return per[keys[0]] if keys else {}
  def extract(rows):
   return [(r['id'],matched(r)) for r in rows if r['dataset']==ds]
  train=extract(tr);validation=extract(val)
  datasets=[('217',validation,later)]
  if ds.startswith('HCP'):
   second={}
   for pid,_ in validation:
    for _,_,p,_ in pairs.get(('A01' if ds=='HCP-YA' else 'A02',pid),[]):
     a=np.loadtxt(p,dtype=np.float32);second.setdefault(pid,{})[ds+'/'+e.SIZES[len(a)]]=a
   datasets=[('217',validation,second)]
  if ds=='HCP-Aging':
   datasets.append(('72',[(str(i),{k:x for k,(x,_) in scans(r).items()}) for i,r in enumerate(cache['validation'])],{str(i):{k:x for k,(x,_) in scans(r).items()} for i,r in enumerate(cache['second'])}))
  cells=sorted(set().union(*(r.keys() for _,r in train)))
  for a,b in itertools.permutations(cells,2):
   fit=[r for _,r in train if a in r and b in r]
   if not fit:continue
   o=mapping(a+'|'+b);ia=np.triu_indices(o.shape[0],1);ib=np.triu_indices(o.shape[1],1)
   x=np.stack([r[b][ib] for r in fit]);y=np.stack([r[a][ia] for r in fit])
   mx=np.nan_to_num(np.nanmean(x,0));my=np.nanmean(y,0);x=np.nan_to_num(x-mx);y=np.nan_to_num(y-my)
   gram=x@x.T;lam=float(.01*gram.trace()/len(gram));assert lam>0
   gram.flat[::len(gram)+1]+=lam
   for label,people,nextscan in datasets:
    sample=[(p,r) for p,r in people if a in r and b in r]
    if not sample:continue
    xt=np.stack([np.nan_to_num(r[b][ib]-mx) for _,r in sample])
    ridge=solve(gram.astype(float),(xt@x.T).T,assume_a='pos').T@y+my
    errors=defaultdict(list)
    for i,(pid,r) in enumerate(sample):
     src=r[b];valid=np.isfinite(src);np.fill_diagonal(valid,False)
     num=(o@np.where(valid,src,0)@o.T)[ia];mass=(o@valid.astype(float)@o.T)[ia]
     spatial=np.divide(num,mass,out=my.copy().astype(float),where=mass>0)
     for t,z in [('same',r[a]),('cross',nextscan.get(pid,{}).get(a))]:
      if z is None:continue
      z=z[ia];ok=np.isfinite(z)&np.isfinite(my);assert ok.any()
      errors[t].append([np.mean((p[ok]-z[ok])**2) for p in [my,spatial,ridge[i]]])
    for t,err in errors.items():
     base,sp,rr=np.mean(err,0);results.append(dict(panel=label,source=b,target=a,scan=t,people=len(err),train=len(fit),ridge_lambda=lam,projection_E=100*(1-sp/base),ridge_E=100*(1-rr/base)))
   save('scan_specific_progress' if len(sys.argv)>2 else 'translation_progress',results)
 save('scan_specific' if len(sys.argv)>2 else 'translation',results)
if __name__=='__main__':
 torch.set_num_threads(1)
 {'hidden':hidden,'translation':translate}[sys.argv[1]]()
