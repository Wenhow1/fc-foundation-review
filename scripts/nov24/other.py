from probes import *
import subprocess
def call(sh,*args):subprocess.run(['bash',str(R/'code'/sh),*map(str,args)],check=True)
def score(task,folder):
 d=Path(folder);_,rows,folds,_=context(task);p=probe(np.load(d/'x.npy',mmap_mode='r'),rows,folds)
 npz(d/'p.npz',p=p);(d/'x.npy').unlink()
def variations(which):
 scales=('Yeo7','Yeo17','CAB','S100','Tian','S200')
 if which=='B2':
  for seed in seeds:
   for s in ('full',*scales):
    if not (P/'recon'/f'{s}_{seed}.npy').exists():call('variant.sh','recon',seed,s)
  rr=[]
  for s in scales:
   v=np.mean([np.load(P/'recon'/f'full_{seed}.npy')-np.load(P/'recon'/f'{s}_{seed}.npy') for seed in seeds],axis=0)
   for m,x in zip(('REST1','REST2','v21_217'),v):rr.append(dict(scale=s,endpoint=m,**stat(x)))
  table(O/'B2_reconstruction.tsv',rr)
 rr=[]
 for task in tasks:
  rows,folds,views,y,W,domains,labels,xyz,H,base=load(task);w=weights(len(y));ref=draws(y,base,w)
  for ep in ([20] if which=='B2' else [5,10,15,20]):
   ss={}
   for fam,s in ([('S2',s) for s in scales] if which=='B2' else [('S2','full'),('constant','full')]):
    values=[]
    for i,seed in enumerate(seeds):
     d=P/which/task/f'{fam}_{ep}_{s}_{seed}'
     if which=='B5' and fam=='S2' and ep==20:p=base[i]
     else:
      if not (d/'p.npz').exists():
       call('variant.sh',task,fam,seed,ep,s,d)
       call('probe.sh','other','score',task,d)
      p=np.load(d/'p.npz')['p']
     values.append(p);rr.append(dict(task=task,epoch=ep,arm=fam+'_'+s,seed=seed,**stat(draws(y,[p],w))))
    v=draws(y,values,w);ss[fam]=v
    rr.append(dict(task=task,epoch=ep,arm=fam+'_'+s,seed='mean',**stat(v)))
    if which=='B2':rr.append(dict(task=task,epoch=ep,arm='drop_'+s,seed='mean',**stat(ref-v)))
   if which=='B5':rr.append(dict(task=task,epoch=ep,arm='S2_minus_constant',seed='mean',**stat(ss['S2']-ss['constant'])))
   table(O/f'{which}_probe.tsv',rr)
def b3(t):
 work(t,'roi');rows,folds,views,y,W,dom,labels,xyz,H,_=load(t);w=weights(len(y));d=P/t
 v=np.load(d/'roi.npz')['p'].transpose(1,0,2);f=np.load(d/'rawroi.npz')['p']
 rr=[];net=[]
 for arm,bank in [('V4_S2',v),('raw',f[:,None,:])]:
  stats=np.stack([draws(y,pp,w) for pp in bank]);order=np.argsort(-stats[:,0],kind='stable')
  rr.extend(dict(model=arm,rank=j+1,roi=labels[k],**stat(stats[k])) for j,k in enumerate(order))
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig,ax=plt.subplots(figsize=(6,6));ord2=order[::-1];art=ax.scatter(*xyz[ord2,:2].T,c=stats[ord2,0],s=30,cmap='viridis');ax.scatter(*xyz[order[:10],:2].T,s=80,facecolors='none',edgecolors='red');ax.set_aspect('equal');ax.set(title=f'{t}: {arm}, ROI probe AUROC',xlabel='MNI x (mm)',ylabel='MNI y (mm)');fig.colorbar(art,ax=ax);fig.savefig(O/f'{t}_ROI_{arm}.png',dpi=150);plt.close(fig)
  root=FC/'ops/task29/inputs/base';idx=read(root/'index.json');cells=sorted({item[2] for item in views})
  for cell in cells:
   p=root/idx[cell]['file'];assert digest(p)==idx[cell]['sha256']
   with np.load(p) as z:
    for scale in ('Yeo7_strict','CAB12'):
     for j,col in enumerate(z[scale].T):
      if col.sum():net.append(dict(model=arm,cell=cell,scale=scale,network=j+1,**stat(np.average(stats,axis=0,weights=col))))
 table(O/f'{t}_ROI.tsv',rr);table(O/f'{t}_networks.tsv',net)
if __name__=='__main__':
 if sys.argv[1]=='score':score(*sys.argv[2:])
 elif sys.argv[1]=='B3':b3(sys.argv[2])
 else:variations(sys.argv[1])
