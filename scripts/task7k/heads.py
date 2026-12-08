"""CPU-only S1/P1. Person-level probabilities stay in the private run."""
from pathlib import Path
import sys,os
D=Path(__file__).resolve().parent;J=D.parent/'task7-j';H=D.parent/'task7-h'
sys.path.insert(0,str(J))
from native import T,h,f,torch,np,FormalBN,legacy,inputs,fit,auc
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
base=T/'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1'
job=base/'development'
sha=f.digest(base/'epoch_020.pt');assert sha==h.read(job/'complete.json')['checkpoint']
model=FormalBN('full','region');model.load_state_dict(torch.load(base/'epoch_020.pt',map_location='cpu',mmap=True,weights_only=False)['model']);model.eval()
mode=sys.argv[1]
def paired(scores,y,fold):
    rng=np.random.default_rng(11);result=np.zeros((len(scores),2001))
    for k in range(5):
        a=np.flatnonzero((fold==k)&(y==0));b=np.flatnonzero((fold==k)&(y==1))
        ix=np.vstack([np.r_[a,b],np.c_[rng.choice(a,(2000,len(a))),rng.choice(b,(2000,len(b)))]])
        for j,p in enumerate(scores):
            result[j]+=(rankdata(p[ix],axis=1)[:,len(a):].sum(1)-len(b)*(len(b)+1)/2)/(5*len(a)*len(b))
    return result
def run(task):
    _,rows=h.roster(job,task,False);source,_=f.approved_rows(job,task)
    pairs=[(r,s) for r,s in zip(rows,source) if mode!='S1' or len(r['atlases'])==2]
    n=len(pairs);keys=np.array([r['key'] for r,s in pairs]);y=np.array([r['y'] for r,s in pairs])
    fold=np.array([r['fold'] for r,s in pairs]);atlas=sorted({a for r,s in pairs for a in r['atlases']})
    sites=h.read(T/'sites.private.json')
    if task=='asd':sites={r['key']:r['site'] for r in h.read(T.parent/'task30/private/asd.json')}
    site=np.array([sites[k] if task!='ucla' else 'UCLA' for k in keys])
    if mode=='P1':
        strata=[str(v)+'/'+s for v,s in zip(y,site)]
        for k,(_,ix) in enumerate(StratifiedKFold(5,shuffle=True,random_state=11).split(keys,strata)):fold[ix]=k
    assert len(set(keys))==n
    bank={};logs={};seen=set()
    for a in atlas:
        ix=np.array([i for i,(r,s) in enumerate(pairs) if a in r['atlases']]);xs=[]
        for i in ix:
            r,s=pairs[i];path=H/'features'/(h.digest(keys[i].encode())+'-'+a+'.npz')
            if path.exists():
                with np.load(path) as z:xs.append(z['native'].ravel())
            else:
                at,fc,xyz=next(iter(legacy.e.w.views(dict(s,atlases=[a]),legacy.e.DATA,seen)));assert at==a
                with torch.no_grad():xs.append(model.encode([inputs(s['dataset']+'/'+a,fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)])[0].numpy().ravel())
        x=np.asarray(xs,dtype=float);K=np.zeros((n,n));K[np.ix_(ix,ix)]=x@x.T;del x,xs
        o,inner,logs[a]=fit(K,y,np.repeat('all',n),fold,keys,keys,np.isin(np.arange(n),ix));bank[a]=(o,inner)
        h.write(D/(mode+'-status.json'),dict(task=task,atlas=a))
    p=np.stack([bank[a][0] for a in atlas],axis=1);mean=np.nanmean(p,axis=1);outer=np.zeros(n);order=[]
    for k in range(5):
        v=np.stack([bank[a][1][k] for a in atlas],axis=1);common=np.isfinite(v).all(1)
        assert not common[fold==k].any()
        if mode=='S1':
            assert common.sum()==sum(fold!=k)
            lr=LogisticRegression(C=1,fit_intercept=False,class_weight='balanced',solver='lbfgs').fit(v[common]-.5,y[common])
            outer[fold==k]=lr.predict_proba(p[fold==k]-.5)[:,1];order.append(lr.coef_[0].tolist())
        else:
            ranks=sorted(range(len(atlas)),key=lambda j:-auc(y[common],v[common,j],np.repeat('all',sum(common))))
            order.append([atlas[j] for j in ranks])
            for i in np.flatnonzero(fold==k):outer[i]=next(p[i,j] for j in ranks if np.isfinite(p[i,j]))
    o=paired([outer],y,fold)[0,0];acc=np.mean([np.mean((outer[fold==k]>=.5)==y[fold==k]) for k in range(5)])
    rec=dict(task=task,n=n,sha=sha,auc=o,acc=acc,atlas=atlas,fold_parameters=order)
    if mode=='S1':
        ref=h.read(H/(task+'-aggregate.json'))['reference'];best=atlas.index(ref.split('/')[1])
        orig=h.read(H/(task+'.private.json'));assert orig['keys']==keys.tolist() and orig['fold']==fold.tolist()
        for j,a in enumerate(atlas):np.testing.assert_allclose(p[:,j],orig['prob']['native/'+a],atol=1e-6)
        err=(p>=.5)!=y[:,None]
        boot=paired([outer,p[:,best],mean,np.array(orig['prob']['P'])],y,fold)
        rec.update(reference=ref,prob_corr=float(np.corrcoef(p.T)[0,1]),both_wrong=int(err.all(1).sum()),one_wrong=int((err.sum(1)==1).sum()),both_right=int((~err).all(1).sum()),comparisons={})
        for j,name in enumerate(['best','P_native','P_H1'],1):
            diff=boot[0]-boot[j];rec['comparisons'][name]=[boot[j,0],diff[0],*np.quantile(diff[1:],[.025,.975])]
    h.write(D/(mode+'-'+task+'.private.json'),dict(keys=keys.tolist(),y=y.tolist(),fold=fold.tolist(),sites=site.tolist(),pred=outer.tolist(),history=logs))
    h.write(D/(mode+'-'+task+'.json'),rec)
for t in (('ucla','asd') if mode=='S1' else ('ucla','adhd','asd')):
    if not (D/(mode+'-'+t+'.json')).exists():run(t)
