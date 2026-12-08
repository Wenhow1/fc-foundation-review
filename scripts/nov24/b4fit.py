from probes import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
def run(task):
 _,rows,folds,_=context(task);y=np.array([r['y'] for r in rows]);root=P/'B4'/task;bank={};rosters={}
 for dd in sorted(root.iterdir()):
  if not dd.is_dir():continue
  a=dd.name;rosters[a]=np.array(read(dd/'11/done.json')['ids'])
  for m in ('raw',*seeds):
   dd2=dd/str(11 if m=='raw' else m);assert read(dd2/'done.json')['ids']==rosters[a].tolist()
   for n in ('native','common'):bank[m,a,n]=np.load(dd2/(('raw' if m=='raw' else '')+n+'.npy'),mmap_mode='r')
 names=list(rosters);assert len(names)>=2
 def pack(m,atl,kind,people):
  x=[];ids=[]
  for a in atl:
   mask=np.isin(rosters[a],people);ids.extend(rosters[a][mask]);x.extend(bank[m,a,kind][mask])
  return np.asarray(x),np.array(ids,dtype=int)
 def learn(m,train,test,kind,src,testsets):
  x,i=pack(m,src,kind,train);assert len(x)>0
  w=1/np.bincount(i)[i];sc=StandardScaler().fit(x,sample_weight=w)
  xx=sc.transform(x)/np.sqrt(x.shape[1]);trans={}
  for a in testsets:
   z,j=pack(m,[a],kind,test);trans[a]=(sc.transform(z)/np.sqrt(x.shape[1]),j)
  def predict(C):
   lr=LogisticRegression(C=C,max_iter=1000).fit(xx,y[i],sample_weight=w)
   return {a:(j,lr.predict_proba(z)[:,1]) for a,(z,j) in trans.items()}
  return predict
 res=[];maps={}
 for tag,src,target,kind in [('joint',names,names,'common')]+[(f'leave_{a}',[b for b in names if b!=a],[a],'common') for a in names]+[(f'native_{a}',[a],[a],'native') for a in names]:
  for m in ('raw',*seeds):
   cache=P/'B4_predictions'/task/f'{tag}_{m}.npz'
   if cache.is_file():
    with np.load(cache) as saved:
     for a in saved.files:maps[tag,a,m]=saved[a]
    continue
   pred={a:np.full(len(y),np.nan) for a in target}
   for te in folds:
    tr=np.setdiff1d(np.arange(len(y)),te);scores=np.zeros(3);cs=(.01,1.,100.)
    for left,right in exp.nested(rows,tr):
     fn=learn(m,left,right,kind,src,src)
     for j,c in enumerate(cs):
      rr=fn(c);v=np.zeros(len(y));n=np.zeros(len(y))
      for ids,p in rr.values():v[ids]+=p;n[ids]+=1
      ok=n>0;scores[j]+=roc_auc_score(y[ok],v[ok]/n[ok])
    r=learn(m,tr,te,kind,src,target)(cs[scores.argmax()])
    for a,(ids,p) in r.items():pred[a][ids]=p
   if tag=='joint':
    mat=np.stack(list(pred.values()));ct=np.isfinite(mat).sum(0);pred['person_mean']=np.divide(np.nansum(mat,0),ct,out=np.full(len(y),np.nan),where=ct>0)
   npz(cache,**pred)
   for a,p in pred.items():maps[tag,a,m]=p
 for tag,a,m in list(maps):
  if m!=11:continue
  for label,arms in [('S2',seeds),('raw',['raw'])]:
   p=np.stack([maps[tag,a,s] for s in arms]);ok=np.isfinite(p).all(0);w=weights(ok.sum());res.append(dict(task=task,training=tag,test=a,model=label,n=int(ok.sum()),**stat(draws(y[ok],p[:,ok],w))))
 table(O/f'B4_{task}.tsv',res)
 paired=[]
 def contrast(arm1,arm2,a,label):
  x=np.stack([maps[t,a,s] for t,s in arm1]);z=np.stack([maps[t,a,s] for t,s in arm2]);ok=np.isfinite(x).all(0)&np.isfinite(z).all(0)
  w=weights(ok.sum());diff=draws(y[ok],x[:,ok],w)-draws(y[ok],z[:,ok],w)
  paired.append(dict(task=task,test=a,contrast=label,n=int(ok.sum()),**stat(diff)))
 for a in names:
  for tag in ('joint',f'leave_{a}'):
   for label,group in [('S2',seeds),('raw',['raw'])]:
    contrast([(tag,s) for s in group],[(f'native_{a}',s) for s in group],a,f'{label}_{tag}_minus_native')
 for a in [*names,'person_mean']:
  contrast([('joint',s) for s in seeds],[('joint','raw')],a,'joint_S2_minus_raw')
 table(O/f'B4_{task}_paired.tsv',paired)
if __name__=='__main__':run(sys.argv[1])
