"""Frozen CPU assessment; same people, folds and native priority as task seven rule b."""
import sys,os,json,math,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
D=Path(__file__).resolve().parent;J=D.parent/'task7-j';T=D.parent/'task7-stable'
sys.path.insert(0,str(J))
from native import f,h,FormalBN,V2,inputs,legacy,fit,torch
from v2_train import Clean
import design_rest2_72 as reg
from weekend11 import J4_JOBS,TG1_TASK15
from frozen_checkpoint import bind
tag=sys.argv[1];base=T/'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1'
c2_replay=sys.argv[2] if len(sys.argv)==3 and sys.argv[2].startswith('--c2-replay-') else None
if c2_replay:
    assert tag=='C2-s13' and c2_replay in ('--c2-replay-best','--c2-replay-e20')
model,build,ck,p,candidate=bind(tag,c2_replay)
cfg=ck['config'];tg15=tag in TG1_TASK15
if tg15:
    from train_tg1_task15 import score_view,validation_target
dest=D/'eval'/(tag+c2_replay.removeprefix('--c2') if c2_replay else tag)
dest.mkdir(parents=True,exist_ok=True)
def dump(name,x):h.write(dest/name,x)
def boot(y,fold,site,pr):
    rng=np.random.default_rng(11);n=len(y);out=np.zeros((len(pr),2001,2))
    for k in range(5):
        total=0;counts=np.zeros_like(out)
        for s in np.unique(site):
            a=np.flatnonzero((y==0)&(fold==k)&(site==s));b=np.flatnonzero((y==1)&(fold==k)&(site==s))
            if not len(a)*len(b):continue
            ix=np.vstack([np.r_[a,b],np.c_[rng.choice(a,(2000,len(a))),rng.choice(b,(2000,len(b)))]])
            for j,pred in enumerate(pr):
                z=pred[ix];counts[j,:,0]+=rankdata(z,axis=1)[:,len(a):].sum(1)-len(b)*(len(b)+1)/2;counts[j,:,1]+=((z>=.5)==y[ix]).sum(1)
            total+=len(a)*len(b)
        counts[:,:,0]/=total;counts[:,:,1]/=sum(fold==k);out+=counts/5
    diff=out[0]-out[1]
    return dict(n=n,auc=out[0,0,0],acc=out[0,0,1],delta=diff[0].tolist(),ci=np.quantile(diff[1:],[.025,.975],axis=0).T.tolist())
with torch.inference_mode():
    if not (dest/'reconstruction.json').exists():
        aa,bb,coords,den,_,_=reg.inputs_and_reference(archive_root=T.parents[1]/'data',roster_root=T.parent/'task6/split-design')
        from gps_baseline_v1 import make_mask
        from hcp_coordinate_holdout import FAMILIES
        from v2_release import GEOMETRY
        refsha=f.digest(base/'epoch_020.pt')
        residual=tag in ('R1','R2')
        if residual:mu=np.load(J/'formal-means.npz')
        def predict(view,ij,atlas):
            if tg15:
                return score_view(model,view,atlas,ij)
            if tag=='TG1-tgt-B':
                from tg1_target import recovered_pearson
                return recovered_pearson(model,view,atlas,ij)
            if (candidate and candidate.startswith('zero-')) or (tag=='P0zero-C' and atlas in ('CC200','CC200sphere')):view=(view[0],torch.zeros_like(view[1]),view[2])
            z=model.encode([view])[0];parts=[]
            for i in ij.split(2048,1):
                if residual:parts.append(model.predict(z,i)+torch.as_tensor(mu[atlas])[tuple(i)])
                else:
                    u,v=z[i[0]],z[i[1]];parts.append(model.decoder(torch.cat([u+v,(u-v).abs(),u*v],1)).flatten())
            return torch.cat(parts)
        errs=[];ref=[];tangent_errors=[];tangent_den=[]
        for i,(a,b) in enumerate(zip(aa,bb)):
            row=[];tr=[];td=[]
            for v,w in zip(a['views'],b['views']):
                x=v['fc'];mask=make_mask(a,v,'validation',0);ij=mask.triu(1).nonzero().T;atlas=FAMILIES[len(x)]
                g=build('HCP-Aging/'+atlas,x,coords[a['subject_key'][0],len(x)]['true'],mask,None,False)
                if tg15:
                    pred,tg=score_view(model,g,atlas,ij,return_tangent=True)
                    truth=validation_target(w['fc'],atlas,ij)
                    tr.append(np.mean((tg-truth)**2));td.append(np.mean(truth**2))
                elif tag=='TG1-tgt-B':
                    from tg1_target import recovered_pearson,rescan_target
                    pred,tg=recovered_pearson(model,g,atlas,ij,return_tangent=True)
                    truth=rescan_target(w['fc'],atlas,ij)
                    tr.append(np.mean((tg-truth)**2));td.append(np.mean(truth**2))
                else:pred=predict(g,ij,atlas)
                row.append(float((pred.double()-w['fc'][tuple(ij)]).square().mean()))
            if tr:tangent_errors.append(np.mean(tr));tangent_den.append(np.mean(td))
            errs.append(np.mean(row));r=h.read(base/'development/rest72'/f'person-{i:03d}.private.json');assert r['weight']==refsha and h.read(T.parent/'task6-budget-rest2-1203/private/reference'/f'person-{i:03d}.json')['key']==list(a['subject_key'])
            ref.append(np.asarray(r['errors'])[:,1].mean())
        errs=np.array(errs);ref=np.array(ref);den=den[:,:,1].mean(1);rng=np.random.default_rng(11);ix=rng.integers(0,72,(2000,72))
        delta=100*(ref-errs).mean()/den.mean();ci=np.quantile(100*(ref-errs)[ix].mean(1)/den[ix].mean(1),[.025,.975])
        data=Clean();data.use_double_holdout('Clean',design=True);ms=[];cc=[]
        for key in data.validation:
            vv=[]
            for a,x,xyz in data.views(key):
                mask=torch.from_numpy(data.masks[key,a]);ij=mask.triu(1).nonzero().T
                cell=key.split('/')[0]+'/'+a;g=build(GEOMETRY.get(cell,cell),x,xyz,mask,None,False)
                mse=float((predict(g,ij,a).double()-x[tuple(ij)]).square().mean());vv.append(mse)
                if a=='CC200':cc.append(mse)
            ms.append(np.mean(vv))
        if tangent_errors:
            err=np.array(tangent_errors);den_t=np.array(tangent_den)
            score=100*(1-err.mean()/den_t.mean());ci_t=100*(1-err[ix].mean(1)/den_t[ix].mean(1))
            dump('rest-tangent.json',dict(n=72,explained=score,ci95=np.quantile(ci_t,[.025,.975]).tolist(),train_mean_reference=True))
        dump('mse.private.json',dict(keys=data.validation,mse=ms,cc=cc,rest=errs.tolist()))
        summary=dict(n=191,mse=np.mean(ms),training_record=ck['history'][-1]['val_recon'],rest_n=72,
                     rest=100*(1-errs.mean()/den.mean()),delta_rest=delta,ci_rest=ci.tolist())
        if tg15:summary['training_space']='standardized tangent'
        dump('reconstruction.json',summary)
if c2_replay:
    dump('replay.json',dict(epoch=ck['epoch'],sha=f.digest(p),seed=cfg['seed'],entry_sha=f.digest(Path(__file__))))
    sys.exit(0)
if '--rest-only' in sys.argv:
    assert tag=='C2-s12' and cfg['seed']==12 and cfg['arm']=='noSim'
    sys.exit(0)
for task in ('ucla','asd','adhd'):
 if (dest/(task+'.json')).exists():continue
 old=h.read(D.parent/'task7-l'/(task+'.private.json'));keys=np.array(old['keys']);y=np.array(old['y']);fold=np.array(old['fold']);site=np.array(old['sites'])
 _,rows=h.roster(base/'development',task,False);source,_=f.approved_rows(base/'development',task);lookup={r['key']:(r,s) for r,s in zip(rows,source)}
 target='CC200' if task=='asd' else 'Power264';prior=[target]+(['AAL116'] if task=='asd' else [])
 out=np.full(len(y),np.nan);seen=set();alllogs={}
 for a in prior:
    av=np.array([a in lookup[k][0]['atlases'] for k in keys]);ix=np.flatnonzero(av);xs=[]
    for i in ix:
        r,s=lookup[keys[i]];at,fc,xyz=next(iter(legacy.e.w.views(dict(s,atlases=[a]),legacy.e.DATA,seen)));assert at==a
        view=build(s['dataset']+'/'+a,fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)
        if (candidate and candidate.startswith('zero-')) or (tag=='P0zero-C' and a in ('CC200','CC200sphere')):view=(view[0],torch.zeros_like(view[1]),view[2])
        with torch.inference_mode():xs.append(model.encode([view])[0].numpy().ravel())
    x=np.asarray(xs,dtype=float);del xs
    K=np.zeros((len(y),len(y)));K[np.ix_(ix,ix)]=x@x.T
    prob,_,logs=fit(K,y,site,fold,keys,keys,av);alllogs[a]=logs;sel=av&~np.isfinite(out);out[sel]=prob[sel]
    if tag=='B11' and a==target and task in ('asd','ucla'):
        regions=[];gradients=[];scores=[];top=[]
        for k in range(5):
            tr=np.flatnonzero(fold[ix]!=k);te=np.flatnonzero(fold[ix]==k);mu=x[tr].mean(0);left=x[tr]-mu;gram=left@left.T;scale=gram.trace()/len(tr)
            eig,u=np.linalg.eigh(gram/scale);keep=eig>max(1,eig[-1])*1e-12;root=eig[keep]**.5;u=u[:,keep]
            c=next(l['C'] for l in logs if l['fold']==k and l['split']==3)
            lr=LogisticRegression(class_weight='balanced',solver='newton-cholesky',C=c,max_iter=2000,tol=1e-8).fit(u*root,y[ix][tr])
            weight=left.T@(u@(lr.coef_[0]/root))/scale;z=x[te]-mu
            np.testing.assert_allclose(1/(1+np.exp(-(z@weight+lr.intercept_))),prob[ix][te],atol=1e-6)
            contributions=(z*weight).reshape(len(te),-1,1024).sum(2)
            regions.append(np.abs(contributions).mean(0));gradients.append(np.linalg.norm(weight.reshape(-1,1024),axis=1));top.append(np.argsort(-regions[-1])[:10])
        jacc=[len(set(i)&set(j))/len(set(i)|set(j)) for k,i in enumerate(top) for j in top[k+1:]]
        dump(task+'-regions.json',dict(n=int(av.sum()),atlas=a,xyz=(xyz*100).tolist(),mean_abs_contribution=np.mean(regions,axis=0).tolist(),gradient_norm=np.mean(gradients,axis=0).tolist(),fold_top10=(np.array(top)+1).tolist(),mean_jaccard=np.mean(jacc)))
    del x,K
 assert np.isfinite(out).all()
 if tag=='B11':np.testing.assert_allclose(out,old['pred']['b_B11'],atol=1e-7)
 dump(task+'.private.json',dict(keys=keys.tolist(),y=y.tolist(),fold=fold.tolist(),site=site.tolist(),p=out.tolist(),history=alllogs))
 dump(task+'.json',boot(y,fold,site,[out,np.array(old['pred']['b_B11'])]))
 if candidate and candidate.split('-')[1]=='C' and task=='asd':
    sel=np.array([target in lookup[k][0]['atlases'] for k in keys]);dump('cc.private.json',dict(keys=keys[sel].tolist(),y=y[sel].tolist(),fold=fold[sel].tolist(),p=out[sel].tolist()))
dump('complete.json',dict(tag=tag,sha=f.digest(p),seed=cfg['seed']))
