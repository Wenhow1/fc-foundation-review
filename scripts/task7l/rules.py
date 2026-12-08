"""Common-person J0 rules and J1 decomposition, one task per CPU worker."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
D=Path(__file__).resolve().parent;J=D.parent/'task7-j';H=D.parent/'task7-h'
sys.path.insert(0,str(J))
from native import T,h,f,torch,FormalBN,inputs,legacy,fit
task=sys.argv[1]
prior={'asd':'CC200','adhd':'Power264','ucla':'Power264'}[task]
base=T/'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1'
sha=f.digest(base/'epoch_020.pt');assert sha==h.read(base/'development/complete.json')['checkpoint']
models=['B11','random','raw']
bank={};data={};summaries={}
for name,(mode,kind) in zip(models,[('trained','native'),('random','native'),('trained','raw')]):
    prefix=J/'native-results'/sha/mode/(task+'-'+kind)
    data[name]=h.read(Path(str(prefix)+'.private.json'))
    summaries[name]=h.read(Path(str(prefix)+'-summary.json'))
for key in ('keys','y','fold','sites'):
    assert all(data[n][key]==data['B11'][key] for n in models)
keys,y,fold,site=(np.array(data['B11'][k]) for k in ('keys','y','fold','sites'))
rows=h.roster(base/'development',task,False)[1];src,_=f.approved_rows(base/'development',task)
lookup={r['key']:(r,s) for r,s in zip(rows,src)}
pairs=[lookup[k] for k in keys]
assert all(r['y']==label and r['fold']==part and s['dataset']+'/'+s['id']==r['key'] for (r,s),label,part in zip(pairs,y,fold))
ats=sorted({a for r,s in pairs for a in r['atlases']});n=len(y)
groups=np.array([r.get('group') or r['key'] for r,s in pairs])
torch.manual_seed(11);rnd=FormalBN('full','region').eval()
b11=FormalBN('full','region').eval();b11.load_state_dict(torch.load(base/'epoch_020.pt',map_location='cpu',mmap=True,weights_only=False)['model'])
def get_scores(a):
    av=np.array([a in r['atlases'] for r,s in pairs]);ix=np.flatnonzero(av)
    kinds=models if task=='adhd' and a==prior else ['B11']
    xs={m:[] for m in kinds};seen=set()
    for i in ix:
        r,s=pairs[i];cache=H/'features'/(h.digest(keys[i].encode())+'-'+a+'.npz')
        if cache.exists() and kinds==['B11']:
            with np.load(cache) as z:xs['B11'].append(z['native'].ravel())
            continue
        at,fc,xyz=next(iter(legacy.e.w.views(dict(s,atlases=[a]),legacy.e.DATA,seen)));assert at==a
        view=inputs(s['dataset']+'/'+a,fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)
        with torch.inference_mode():
            xs['B11'].append(b11.encode([view])[0].numpy().ravel())
            if 'random' in xs:
                xs['random'].append(rnd.encode([view])[0].numpy().ravel())
                xs['raw'].append(fc.numpy()[np.triu_indices(len(fc),1)])
    for m in kinds:
        x=np.asarray(xs.pop(m),dtype=float);K=np.zeros((n,n));K[np.ix_(ix,ix)]=x@x.T;del x
        outer,inner,logs=fit(K,y,site,fold,keys,groups,av)
        bank[m,a]=(outer,inner);h.write(D/f'{task}-{m}-{a}-fit.private.json',logs)
    h.write(D/(task+'-status.json'),dict(atlas=a,stage='single_atlas_complete'))
for a in ats:get_scores(a)
def choices(m,i):
    return next(a for a in summaries[m]['rank'][fold[i]] if a in pairs[i][0]['atlases'])
pred={}
for m in models:
    old=data[m];pred['a_'+m]=np.array(old['p']);b=np.empty(n)
    for i,(r,s) in enumerate(pairs):
        available=r['atlases'];selected=prior if prior in available else available[0]
        if selected!=prior:assert len(available)==1
        if (m,selected) in bank:
            b[i]=bank[m,selected][0][i]
            if choices(m,i)==selected:np.testing.assert_allclose(b[i],old['p'][i],atol=1e-7,rtol=0)
        elif choices(m,i)==selected:b[i]=old['p'][i]
        else:
            # Stored P is the arithmetic mean of exactly two native out-of-fold probabilities.
            assert len(available)==2;b[i]=2*old['P'][i]-old['p'][i]
    assert np.all((b>=0)&(b<=1));pred['b_'+m]=b
outer=np.stack([bank['B11',a][0] for a in ats],axis=1)
np.testing.assert_allclose(np.nanmean(outer,1),data['B11']['P'],atol=1e-7,rtol=0)
stack=np.empty(n);weights=[]
for k in range(5):
    v=np.stack([bank['B11',a][1][k] for a in ats],axis=1)
    for pattern in np.unique(np.isfinite(outer[fold==k]),axis=0):
        test=(fold==k)&(np.isfinite(outer)==pattern).all(1);masked=outer[test][:,pattern]
        if sum(pattern)==1:stack[test]=masked[:,0];continue
        train=np.isfinite(v[:,pattern]).all(1);assert not train[fold==k].any()
        lr=LogisticRegression(C=1,fit_intercept=False,class_weight='balanced').fit(v[train][:,pattern]-.5,y[train])
        stack[test]=lr.predict_proba(masked-.5)[:,1];weights.append(dict(fold=k,atlases=np.array(ats)[pattern].tolist(),weights=lr.coef_[0].tolist()))
pred['c_B11']=stack
if task=='ucla':
    orig=h.read(D.parent/'task7-k/S1-ucla.private.json');assert orig['keys']==keys.tolist()
    np.testing.assert_allclose(stack,orig['pred'],atol=1e-7,rtol=0)
rng=np.random.default_rng(11);au={key:np.zeros(2001) for key in pred}
for k in range(5):
    sub={key:np.zeros(2001) for key in pred};den=0
    for s in np.unique(site):
        neg=np.flatnonzero((fold==k)&(site==s)&(y==0));pos=np.flatnonzero((fold==k)&(site==s)&(y==1))
        if not len(neg)*len(pos):continue
        samples=np.vstack([np.r_[neg,pos],np.c_[rng.choice(neg,(2000,len(neg))),rng.choice(pos,(2000,len(pos)))]])
        den+=len(neg)*len(pos)
        for key,p in pred.items():sub[key]+=rankdata(p[samples],axis=1)[:,len(neg):].sum(1)-len(pos)*(len(pos)+1)/2
    for key in au:au[key]+=sub[key]/(5*den)
def delta(i,j):
    d=au[i]-au[j];return [float(d[0]),*np.quantile(d[1:],[.025,.975]).tolist()]
diff={i+' minus '+j:delta(i,j) for i,j in [('b_B11','a_B11'),('c_B11','a_B11'),('c_B11','b_B11')]+[(r+'_'+i,r+'_'+j) for r in ('a','b') for i,j in [('B11','random'),('random','raw')]]}
check=h.read(J/('J1-'+task+'.json'))
np.testing.assert_allclose([au['a_'+m][0] for m in models],check['auc'],atol=1e-12)
for i,j,label in [('B11','random','B11-random'),('random','raw','random-raw')]:
    np.testing.assert_allclose(delta('a_'+i,'a_'+j),check['paired'][label],atol=1e-12)
h.write(D/(task+'.private.json'),dict(keys=keys.tolist(),fold=fold.tolist(),sites=site.tolist(),y=y.tolist(),pred={k:p.tolist() for k,p in pred.items()}))
h.write(D/(task+'.json'),dict(n=n,sha=sha,prior=prior,counts={a:sum(a in r['atlases'] for r,s in pairs) for a in ats},auc={k:v[0] for k,v in au.items()},paired=diff,weights=weights))
