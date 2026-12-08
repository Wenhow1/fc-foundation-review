"""Conditional Pearson-input / linear tangent-target arm. Data preparation starts only after TG0."""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
import torch
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from v2_train import Clean,seed
from sklearn.covariance import LedoitWolf
P=D/'tg1-prep'
def token(k,a):
    return hashlib.sha256((k+'/'+a).encode()).hexdigest()
def logarithm(c,inv):
    return spectral(inv@c@inv,np.log)
def spectral(m,fn):
    w,v=np.linalg.eigh(m)
    return (v*fn(w))@v.T

def prepare(post_higham=False):
    global P
    from tg0 import reference,loadts,tsidx,tsdir
    admission=json.loads((D/'tg0-lw/admission.json').read_bytes())
    assert admission['TG0_pass']
    original=P
    audit=D/'tg1-higham-audit'
    excluded=set()
    if post_higham:
        rows=json.loads((audit/'matrices.private.json').read_bytes())
        assert len(rows)==36 and all(r['split']=='train' for r in rows)
        excluded={r['key'] for r in rows if r['excluded'] and r['other_atlases']==0}
        dropped={(r['key'],'Power264') for r in rows if r['excluded']}
        P=audit/'targets'
    P.mkdir(exist_ok=True)
    data=Clean();data.use_double_holdout('Clean',design=True)
    assert len(data.train)==3717 and not set(data.train)&set(data.validation)
    data.train=[key for key in data.train if key not in excluded]
    groups={};alphas={};tvars=[];rvars=[]
    for k in data.train+data.validation:
        for a,r,_ in data.views(k):
            if post_higham and (k,a) in dropped:continue
            groups.setdefault(a,[]).append(k)
            if k not in tsidx or a not in tsidx[k]:continue
            fits=[LedoitWolf().fit(loadts(tsdir/n,len(r))) for n in tsidx[k][a]]
            if not post_higham:
                np.save(P/(token(k,a)+'.cov.npy'),np.mean([f.covariance_ for f in fits],0))
            if k in data.train:alphas.setdefault(a,[]).extend(f.shrinkage_ for f in fits)
    # Numerical checks use only the pretraining side. An invalid registered shrinkage estimate stops the arm.
    reports=[]
    global_alpha=float(np.median([x for vals in alphas.values() for x in vals]))
    trainset=set(data.train)
    for a,ks in groups.items():
        alpha=float(np.median(alphas[a])) if a in alphas else global_alpha
        cov=[];pearson=[];train_ix=[]
        for i,k in enumerate(ks):
            r=next(x.numpy().astype(float) for at,x,_ in data.views(k) if at==a)
            np.fill_diagonal(r,1)
            file=original/(token(k,a)+'.cov.npy')
            if post_higham and (audit/file.name).exists():file=audit/file.name
            c=np.load(file) if file.exists() else (1-alpha)*r+alpha*np.eye(len(r))
            if np.linalg.eigvalsh(c)[0]<=0:raise ValueError(a+' nonpositive covariance at the registered shrinkage')
            cov.append(c);pearson.append(r)
            if k in trainset:train_ix.append(i)
        cov=np.array(cov);inv=reference(cov[train_ix]);n=cov.shape[1];ii,jj=np.triu_indices(n)
        tri=np.array([logarithm(c,inv)[ii,jj] for c in cov])
        mu=tri[train_ix].mean(0);sd=tri[train_ix].std(0)
        sd[sd<1e-8]=1
        target=(tri-mu)/sd
        for k,y in zip(ks,target):np.save(P/(token(k,a)+'.npy'),y.astype('float32'))
        np.savez(P/(a+'-geometry.npz'),inv=inv,mu=mu,sd=sd,alpha=alpha)
        pear=np.array([r[ii,jj] for r in pearson]);rvars.append((len(train_ix),pear[train_ix].var()));tvars.append((len(train_ix),target[train_ix].var()))
        if len(train_ix)<12:continue
        rng=np.random.default_rng(11);rows=rng.permutation(train_ix)[:200];cut=len(rows)*2//3
        mask=rng.random(len(ii))<.5
        visible=np.where(mask,0.,pear[rows]);assert (visible[:,mask]==0).all()
        X=visible[:,~mask];Y=target[rows][:,mask];xt=X[:cut];xv=X[cut:]
        xm=xt.mean(0);xt=xt-xm;xv=xv-xm;scale=np.mean((xt*xt).sum(1))
        gram=xt@xt.T/scale;cross=xv@xt.T/scale;yc=Y[:cut].mean(0)
        coef=np.linalg.solve(gram+np.eye(cut),Y[:cut]-yc)
        pred=cross@coef+yc
        var=np.mean((Y[cut:]-yc)**2)
        null_pred=cross@np.linalg.solve(gram+np.eye(cut),Y[rng.permutation(cut)]-yc)+yc
        null_loss=np.mean((null_pred-Y[cut:])**2)/var
        oracle_ratio=float(np.mean((pred-Y[cut:])**2)/var)
        null_per_person=np.mean((Y[cut:]-yc)**2,axis=1)
        resample=rng.integers(0,len(null_per_person),(2000,len(null_per_person)))
        chance=np.quantile(null_per_person[resample].mean(1)/var,[.025,.975])
        reports.append(dict(atlas=a,shuffle_ratio=float(null_loss),null_sampling_interval=chance.tolist(),oracle_ratio=oracle_ratio,
                            shuffle_consistent=bool(chance[0]<=null_loss<=chance[1]),oracle_closer_to_variance=bool(oracle_ratio>.5),masked_zero=True))
    ratio=sum(n*v for n,v in tvars)/sum(n*v for n,v in rvars)
    (P/'scales.json').write_text(json.dumps(dict(variance_ratio=ratio)))
    # Publish the observed ratios. Their interpretation follows the registered task-12 audit.
    (P/'oracle-results.json').write_text(json.dumps(reports))
    actual=CleanTargets();actual.use_double_holdout('Clean',design=True)
    k=actual.train[0];v=actual.views(k)[0];g,ij,_=actual.example(k,v,1,0,'full')
    off=ij[:,ij[0]!=ij[1]]
    assert (g[1][tuple(off)]==0).all()
    (P/'mask-receipt.json').write_text(json.dumps(dict(masked_zero=True,checked_edges=off.shape[1])))
    passed=dict(target_shuffle=bool(reports) and all(x['shuffle_consistent'] for x in reports),
                linear_oracle=bool(reports) and all(x['oracle_closer_to_variance'] for x in reports),
                masked_zero=True)
    if post_higham:
        passed.update(training_n=len(data.train),validation_n=len(data.validation),
                      excluded_people=len(excluded),checked_atlases=len(reports))
    result=(audit if post_higham else D/'tg0-lw')/'leakage-checks.json'
    tmp=result.with_suffix('.tmp');tmp.write_text(json.dumps(passed));tmp.replace(result)
class CleanTargets(Clean):
    def example(self,key,view,epoch,side,arm,validation=False):
        g,ij,_=super().example(key,view,epoch,side,arm,validation)
        a,fc,_=view;n=len(fc)
        y=torch.from_numpy(np.load(P/(token(key,a)+'.npy')))
        gen=np.random.RandomState(seed(11,key,a,epoch,side,'tg-diagonal'))
        di=torch.from_numpy(np.flatnonzero(gen.rand(n)<.5));ij=torch.cat([ij,torch.stack([di,di])],dim=1)
        i,j=ij;pos=i*n-i*(i-1)//2+j-i
        return g,ij,y[pos]
if __name__=='__main__' and sys.argv[1] in ('prepare','prepare-post-higham'):
    prepare(post_higham=sys.argv[1]=='prepare-post-higham')
elif __name__=='__main__':
    name,mode=sys.argv[1:3]
    assert name=='TG1-tgt-B'
    ratio=json.loads((P/'scales.json').read_bytes())['variance_ratio']
    src=(T/'v2_train.py').read_text()
    def swap(old,new):
        global src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    swap('data=Clean()','data=CleanTargets()')
    swap('d=isolated_directory(args,original) if repairing else original',"d=D/'jobs'/name/args.mode;cfg.update(task11=name,tg_scale=ratio)")
    swap("pr['prediction_sd'] < .01","pr['prediction_sd'] < .01*math.sqrt(ratio)")
    swap("score>.05 and history and history[-1]['val_recon']>.05","score>.05*ratio and history and history[-1]['val_recon']>.05*ratio")
    swap("record.update(extra,spike=score>.05)","record.update(extra,spike=score>.05*ratio)")
    swap("and args.decoder=='linear' and args.arm=='full' and","and 'tg_scale' not in cfg and args.decoder=='linear' and args.arm=='full' and")
    if mode!='smoke':
        torch.cuda.set_per_process_memory_fraction(min(1,(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory))
    sys.argv=['v2_train.py',mode,'--stable','--decoder','linear','--arm','full','--seed','11','--batch','16','--cohort','design-clean','--through',os.environ.get('THROUGH','20')]
    exec(compile(src,str(T/'v2_train.py'),'exec'),dict(globals(),__file__=str(T/'v2_train.py')))

def recovered_pearson(model,g,atlas,selected,return_tangent=False):
    """Decode all tangent coordinates, undo train-side scaling, return selected Pearson edges."""
    h=model.encode([g])[0];n=len(h)
    all_ij=torch.triu_indices(n,n,device=h.device)
    vals=[]
    for ij in all_ij.split(1024,1):
        left,right=h[ij[0]],h[ij[1]]
        vals.append(model.decoder(torch.cat((left+right,(left-right).abs(),left*right),1)).flatten().double().cpu().numpy())
    cfg=np.load(P/(atlas+'-geometry.npz'));vec=np.concatenate(vals)*cfg['sd']+cfg['mu']
    i,j=np.triu_indices(n);m=np.zeros((n,n));m[i,j]=vec;m[j,i]=vec
    half=np.linalg.inv(cfg['inv']);cov=half@spectral(m,np.exp)@half
    scale=np.sqrt(cov.diagonal());corr=cov/scale[:,None]/scale[None,:]
    assert np.isfinite(corr).all()
    restored=torch.from_numpy(corr[tuple(selected.cpu())])
    if not return_tangent:return restored
    rows,cols=selected.cpu().numpy()
    pos=rows*n-rows*(rows-1)//2+cols-rows
    return restored,np.concatenate(vals)[pos]

def rescan_target(fc,atlas,selected):
    cfg=np.load(P/(atlas+'-geometry.npz'))
    arr=fc.numpy().astype(float);np.fill_diagonal(arr,1.)
    cov=(1-float(cfg['alpha']))*arr+float(cfg['alpha'])*np.eye(len(arr))
    if np.linalg.eigvalsh(cov)[0]<=0:raise ValueError('nonpositive registered rescan covariance')
    ii,jj=np.triu_indices(len(arr));scaled=(logarithm(cov,cfg['inv'])[ii,jj]-cfg['mu'])/cfg['sd']
    i,j=selected.cpu().numpy()
    return scaled[i*len(arr)-i*(i-1)//2+j-i]
