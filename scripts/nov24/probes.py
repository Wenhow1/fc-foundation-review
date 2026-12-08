import csv,hashlib,itertools,json,os,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from build import data,exp,PRIVATE,read,dump
from statistics24 import linear
from cohorts import digest
from report import table
from metrics40 import weights
FC=Path('/root/autodl-tmp/fc');R=FC/'runs/nov24';P=R/'private';O=R/'reports';BASE=FC/'runs/task33_downstream'
tasks=('asd','adhd','sz_cobre','sz_ucla','sz_pooled');seeds=(11,12,13)
def context(t):
 spec,rows,folds,views=data(t)
 if t=='adhd':
  fix=FC/'runs/task30_adhd_single';f=fix/'private/index.json';assert digest(f)==read(fix/'source.json')['index_sha256']
  ix=read(f);assert len(ix)==114
  import torch
  for i,r in enumerate(rows):
   if r['key'] in ix:
    e=ix[r['key']];p=fix/'private'/e['file'];assert digest(p)==e['sha256']
    _,xyz,cell=views[i];views[i]=(torch.from_numpy(np.load(p)),xyz,cell)
 return spec,rows,folds,views
def probe(X,rows,folds):
 y=np.array([r['y'] for r in rows]);p=np.empty(len(y))
 for te in folds:
  te=np.asarray(te);tr=np.setdiff1d(np.arange(len(y)),te)
  p[te]=linear(X,y,tr,te,exp.nested(rows,tr),False,False)[0][:,1]
 return p
def auc(y,p):return np.mean([roc_auc_score(y,x) for x in p])
def draws(y,p,w):
 # Subject multiplicities; exact midrank concordance.
 total=0
 for x in p:
  ix=np.argsort(x,kind='stable');start=np.r_[0,np.flatnonzero(np.diff(x[ix]))+1]
  pos=np.add.reduceat(w[:,ix]*y[ix],start,axis=1);neg=np.add.reduceat(w[:,ix]*(1-y[ix]),start,axis=1)
  total+=(pos*(neg.cumsum(1)-.5*neg)).sum(1)/(pos.sum(1)*neg.sum(1))
 return total/len(p)
def stat(x):
 lo,hi=np.quantile(x[1:],[.025,.975]);return dict(estimate=x[0],low=lo,high=hi)
def load(t):
 spec,rows,folds,views=context(t);y=np.array([r['y'] for r in rows])
 wh=R/'W_full';idx=read(wh/'index.json')
 cells=set(v[2] for v in views);banks=[idx[c] for c in cells]
 assert len({b['sha256'] for b in banks})==1
 b=banks[0];f=wh/b['file'];assert digest(f)==b['sha256']
 with np.load(f) as z:W=z['positive_l1'].T.copy();domains=z['domains'].tolist();labels=z['labels'].tolist()
 assert W.shape==(len(labels),59) and np.allclose(W.sum(0),1,atol=1e-6)
 coord=list(csv.DictReader((R/('ABIDE_AAL116.tsv' if t=='asd' else 'ADHD_Power264.tsv')).open(),delimiter='\t'))
 assert [r['label'] for r in coord]==labels
 xyz=np.asarray([[float(r[k]) for k in ('x_mm','y_mm','z_mm')] for r in coord])
 H=[];base=[]
 for seed in seeds:
  d=BASE/'private'/f'V4_{seed}'/t;mark=read(d/'features.json')
  assert mark['roster']==spec['roster_sha256'] and mark['n']==len(y)
  h=np.load(d/'features.npy',mmap_mode='r');H.append(h.reshape(len(y),len(W),512))
  p=np.empty(len(y))
  for k,te in enumerate(folds):
   with np.load(d/f'fold{k}.npz') as z:np.testing.assert_array_equal(z['te'],te);p[te]=z['test']
  base.append(p)
 return rows,folds,views,y,W,domains,labels,xyz,H,np.stack(base)
def npz(path,**values):
 p=Path(path);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**values);tmp.replace(p)
def plot(t,name,xyz,maps,titles):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(2,5,figsize=(16,6.5),layout='constrained');vmax=np.max(maps);vmin=np.min(maps)
 for ax,vals,title in zip(axs.flat,maps,titles):
  order=np.argsort(vals);ax.scatter(xyz[:,0],xyz[:,1],s=11,color='0.85')
  art=ax.scatter(xyz[order,0],xyz[order,1],c=vals[order],s=18,cmap='viridis',vmin=vmin,vmax=vmax)
  ax.set_aspect('equal');ax.set_title(title.replace('.','\n'),fontsize=8);ax.set_axis_off()
 fig.colorbar(art,ax=axs,label='Concept weight' if name=='concepts' else 'ROI weight');fig.suptitle(f'{t} · axial MNI coordinates (left = left)')
 fig.savefig(O/f'{t}_{name}.png',dpi=160);plt.close(fig)
def work(t,action,j=0):
 if action=='perm' and (P/t/f'null{j}.npz').is_file():return
 rows,folds,views,y,W,names,labs,xyz,H,base=load(t);d=P/t;d.mkdir(exist_ok=True,parents=True)
 if action=='flat':
  if (O/f'{t}_fc_pairs.tsv').exists() and (O/f'{t}_Z.tsv').exists():return
  res=[]
  for h in H:res.append(probe((W.T@h).reshape(len(y),-1),rows,folds))
  w=weights(len(y));a=draws(y,res,w);b=draws(y,base,w)
  table(O/f'{t}_Z.tsv',[dict(method=m,**stat(v)) for m,v in [('Z',a),('H',b),('Z-H',a-b)]])
  x=np.stack([W.T@v[0].numpy()@W for v in views]);diff=x[y==1].mean(0)-x[y==0].mean(0)
  rr=[dict(concept1=names[i],concept2=names[k],cases=int(y.sum()),controls=int((1-y).sum()),patient_mean=float(x[y==1,i,k].mean()),control_mean=float(x[y==0,i,k].mean()),delta=float(diff[i,k])) for i,k in itertools.combinations(range(59),2)]
  table(O/f'{t}_fc_pairs.tsv',sorted(rr,key=lambda r:-abs(r['delta'])))
 elif action in ('true','perm','roi'):
  isroi=action=='roi';perm=action=='perm';path=d/(f'null{j}.npz' if perm else action+'.npz')
  if path.exists() and (not isroi or (d/'rawroi.npz').exists()):return
  if perm:
   rng=np.random.default_rng(np.random.SeedSequence([1124,j,len(W)]));idx=np.arange(len(W));side=np.sign(xyz[:,0])
   for s in np.unique(side):
    ids=np.flatnonzero(side==s);idx[ids]=rng.permutation(ids)
   W=W[idx]
  predictions=[]
  for h in H:
   z=h if isroi else W.T@h
   predictions.append([probe(z[:,k,:],rows,folds) for k in range(z.shape[1])])
  preds=np.asarray(predictions)
  if perm:npz(path,auc=np.array([auc(y,p) for p in preds.transpose(1,0,2)]))
  else:
   npz(path,p=preds)
   if isroi:
    x=np.stack([v[0].numpy() for v in views]);raw=[probe(x[:,k,:],rows,folds) for k in range(len(W))]
    npz(d/'rawroi.npz',p=raw)
 elif action=='report':
  pp=np.load(d/'true.npz')['p'].transpose(1,0,2);scores=np.array([auc(y,p) for p in pp]);null=np.stack([np.load(d/f'null{i}.npz')['auc'] for i in range(200)])
  pv=(1+(null>=scores).sum(0))/201;o=np.argsort(pv);q=np.empty(59);q[o]=np.minimum.accumulate((59*pv[o]/np.arange(1,60))[::-1])[::-1].clip(0,1)
  order=np.argsort(-scores,kind='stable');w=weights(len(y))
  table(O/f'{t}_concepts.tsv',[dict(rank=n+1,concept=names[k],**stat(draws(y,pp[k],w)),p=pv[k],q=q[k]) for n,k in enumerate(order)])
  plot(t,'concepts',xyz,W[:,order[:10]].T,[names[k] for k in order[:10]])
if __name__=='__main__':work(*sys.argv[1:3],int(sys.argv[3]) if len(sys.argv)>3 else 0)
