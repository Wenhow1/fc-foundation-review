"""Space-synchronised joint PCA with train-only bases and a paired REST2 endpoint."""
import hashlib,itertools,sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,solve
from fusion_common import NODES,read,save,sha,quadrant_assignment


def features(inputs,allowed,masks):
    # No targets, subject descriptors, or unobserved values are returned to prediction.
    return tuple(inputs[n][...,masks[n]] for n in allowed)


def score_view(target,scoring_mask,training_mean):
    return target[...,scoring_mask].astype(float),training_mean[scoring_mask]


def load(out):
    receipt=read(out/'input_receipt.json')
    assert sha(out/'split.private.json')==receipt['split_sha256']
    split=read(out/'split.private.json')
    keys=split['keys'];fit=np.array(split['fit']);tune=np.array(split['tune'])
    q=np.array([split['quadrants'][str(i)] for i in tune])
    cl=np.array([k[0] for k in keys])
    g=dict(np.load(out/'geometry.npz',allow_pickle=False))
    X={n:np.load(out/f'rest1_{n}.private.npy',mmap_mode='r') for n in NODES}
    Y={n:np.load(out/f'rest2_{n}.private.npy',mmap_mode='r') for n in NODES}
    return receipt,split,fit,tune,q,cl,g,X,Y


def validate(out):
    rec,split,fit,tune,q,cl,g,X,Y=load(out)
    assert set(fit).isdisjoint(tune) and set(fit)|set(tune)==set(range(1593))
    assert len(fit)==1433 and len(tune)==160 and split['quadrants']==quadrant_assignment(split['keys'],tune)
    # Materialize the main-arm ten-epoch masks as pointers into the four exact geometry masks.
    by_epoch=np.zeros((len(fit),10),dtype=np.uint8)
    for epoch in range(1,11):
        for cohort in ('A01','A02'):
            positions=np.flatnonzero(cl[fit]==cohort)
            def key(position):
                fields=('11','fit',*split['keys'][fit[position]],str(epoch))
                return hashlib.sha256('|'.join(fields).encode()).digest()
            ordered=sorted(positions,key=key)
            by_epoch[ordered,epoch-1]=np.arange(len(ordered))%4
    np.savez(out/'mask_schedule.private.npz',fit_indices=fit,fit_quadrants=by_epoch,
             precheck_indices=tune,precheck_quadrants=q)
    assert np.all((by_epoch>=0)&(by_epoch<=3))
    for cohort in ('A01','A02'):
        for epoch in range(10):
            freq=np.bincount(by_epoch[cl[fit]==cohort,epoch],minlength=4)
            assert np.ptp(freq)<=1
    for name,h in rec['cache_hash'].items():
        assert sha(out/name)==h
    means={};counts={};traces=hashlib.sha256()
    for n in NODES:
        for cohort in ('A01','A02'):
            ix=fit[cl[fit]==cohort] if n==416 else fit
            means[n,cohort]=X[n][ix].mean(0,dtype=float)
    for c in ('A01','A02'):
        for j in range(4):
            members=np.flatnonzero((cl[tune]==c)&(q==j))
            assert len(members)>0
            vis={n:g[f'visible_{c}_{n}_{j}'] for n in NODES}
            score={n:g[f'score_{c}_{n}_{j}'] for n in NODES}
            counts[c+'_'+str(j)]=len(members)
            # Invert support -> rows separately from mask construction.
            for n in NODES:
                r=g[f'row_{c}_{n}'];i,k=np.triu_indices(n,1)
                touched=np.unique(r[g['quadrant']==j]);exterior=np.unique(r[g['quadrant']!=j])
                expected=~(np.isin(i+1,touched)|np.isin(k+1,touched))
                wanted=~np.isin(i+1,exterior)|~np.isin(k+1,exterior)
                assert np.array_equal(expected,vis[n]) and np.array_equal(wanted,score[n]) and wanted.any()
            for m in members:
                inputs={n:X[n][tune[m]] for n in NODES}
                # On every actual precheck input, two constant fills and shuffled hidden entries.
                for n in NODES:
                    mask=vis[n];baseline,=features(inputs,(n,),vis)
                    for kind in (0,1,2):
                        modified=inputs[n].copy()
                        hidden=modified[~mask]
                        modified[~mask]=(-.3125 if kind==0 else .4375 if kind==1 else np.random.default_rng(m+11).permutation(hidden))
                        again,=features({n:modified},(n,),vis)
                        assert np.array_equal(baseline,again)
                        # Deterministic linear-projection probe, before any fitted PCA is admitted.
                        assert np.array_equal(baseline[:64]*.5,again[:64]*.5)
                for a,b in itertools.permutations(NODES,2):
                    # A-only accepts a dict with no B at all. Inject the next person's B1/B2.
                    other=members[(list(members).index(m)+1)%len(members)]
                    ab={a:inputs[a],b:inputs[b]}
                    a_only=features({a:inputs[a]},(a,),vis)
                    shifted={a:inputs[a],b:X[b][tune[other]],'target':Y[b][other]}
                    assert np.array_equal(a_only[0],features(shifted,(a,),vis)[0])
                    single=features(ab,(a,b),vis)
                    again=features(dict(ab,target=Y[b][other]),(a,b),vis)
                    assert all(np.array_equal(v,w) for v,w in zip(single,again))
                    target,mu=score_view(Y[b][m],score[b],means[b,c])
                    direct=np.flatnonzero(score[b])
                    assert np.array_equal(target,Y[b][m,direct]) and np.array_equal(mu,means[b,c][direct])
                    denominator=np.mean((target-mu)**2)
                    assert denominator>0
                    traces.update(np.int64([m,a,b]).tobytes()+direct.tobytes()+np.float64(denominator).tobytes())
    for k in ('A01','A02'):
        cc=[counts[f'{k}_{i}'] for i in range(4)]
        assert max(cc)-min(cc)<=1
    save(out/'gate.json',{'passed':[1,2,3,4,5],'heldout_people':160,'directions':20,'cohort_quadrant_counts':counts,
        'private_mask_schedule_sha256':sha(out/'mask_schedule.private.npz'),'fit_mask_epochs':10,
        'target_denominator_stream_sha256':traces.hexdigest(),'geometry_sha256':sha(out/'geometry.npz'),
        'input_receipt_sha256':sha(out/'input_receipt.json'),'split_sha256':rec['split_sha256'],
        'access':'Only previously fingerprinted 1593 training whitelist; no validation or test cache opened.'})


def coefficients(bases,data,vis,allowed):
    # Equal weight to each view's mean visible-edge residual; no ridge.
    designs=[bases[n][vis[n]]/np.sqrt(vis[n].sum()) for n in allowed]
    observed=[d/np.sqrt(vis[n].sum()) for n,d in zip(allowed,data)]
    design=np.vstack(designs);rhs=np.hstack(observed)
    gram=design.T@design
    ev=np.linalg.eigvalsh(gram)
    if ev[0]<=np.finfo(float).eps*max(design.shape)*ev[-1]:
        return np.linalg.lstsq(design,rhs.T,rcond=None)[0].T
    return solve(gram,design.T@rhs.T,assume_a='pos').T


def evaluate(out):
    rec,split,fit,tune,q,cl,g,X,Y=load(out)
    gate=read(out/'gate.json')
    assert gate['passed']==[1,2,3,4,5] and gate['geometry_sha256']==sha(out/'geometry.npz') and gate['input_receipt_sha256']==sha(out/'input_receipt.json')
    pairs=list(itertools.permutations(NODES,2))
    err=np.full((len(tune),len(pairs),3),np.nan)
    for group in ('both','A01','A02'):
        ix=fit if group=='both' else fit[cl[fit]==group]
        atlas_ids=NODES[:-1] if group=='both' else NODES
        centers={};grams={}
        for n in atlas_ids:
            center=X[n][ix].mean(0,dtype=float)
            gram=np.zeros((len(ix),len(ix)))
            for lo in range(0,len(center),4096):
                sl=slice(lo,lo+4096);chunk=X[n][ix,sl]-center[sl]
                gram+=chunk@chunk.T
            centers[n]=center;grams[n]=gram
        for a,b in itertools.combinations(atlas_ids,2):
            if group!='both' and 416 not in (a,b):continue
            vals,U=eigh(grams[a]+grams[b],subset_by_index=(len(ix)-64,len(ix)-1))
            assert vals[0]>0
            transform=U/np.sqrt(vals)[None,:];bases={}
            for n in (a,b):
                center=centers[n];V=np.empty((len(center),64))
                for lo in range(0,len(center),4096):
                    sl=slice(lo,lo+4096);V[sl]=(X[n][ix,sl]-center[sl]).T@transform
                bases[n]=V
            np.testing.assert_allclose(sum(v.T@v for v in bases.values()),np.eye(64),atol=1e-8)
            for src,dst in ((a,b),(b,a)):
                # The B-only and dual prediction share this exact pair's fitted basis and mean.
                for c in (('A01','A02') if group=='both' else (group,)):
                    mean_ix=fit if dst!=416 else fit[cl[fit]==c]
                    denom_mean=X[dst][mean_ix].mean(0,dtype=float)
                    for j in range(4):
                        who=np.flatnonzero((cl[tune]==c)&(q==j))
                        vis={n:g[f'visible_{c}_{n}_{j}'] for n in (src,dst)}
                        score=g[f'score_{c}_{dst}_{j}']
                        observed={n:X[n][tune[who]] for n in (src,dst)}
                        truth,mu=score_view(Y[dst][who],score,denom_mean)
                        k=pairs.index((src,dst))
                        err[who,k,0]=np.mean((truth-mu)**2,axis=1)
                        for allowed in ((src,),(dst,),(src,dst)):
                            def predict(inputs):
                                raw=features(inputs,allowed,vis)
                                centered=[v-centers[n][vis[n]] for v,n in zip(raw,allowed)]
                                return coefficients(bases,centered,vis,allowed)@bases[dst][score].T+centers[dst][score]
                            pred=predict({n:observed[n] for n in allowed})
                            # Every person and exact pair. In A-only, replace B-REST1 as well as REST2.
                            changed=dict(observed,target=np.roll(truth,1,axis=0))
                            if dst not in allowed:
                                changed[dst]=np.roll(observed[dst],1,axis=0)
                            for n in allowed:
                                changed[n]=np.where(vis[n],observed[n],.125)
                            assert np.array_equal(pred,predict(changed))
                            if dst in allowed:
                                target_again,mu_again=score_view(Y[dst][who],score,denom_mean)
                                assert np.array_equal(target_again,truth) and np.array_equal(mu_again,mu)
                                idx=1 if allowed==(dst,) else 2
                                err[who,k,idx]=np.mean((truth-pred)**2,axis=1)
            print(group,a,b,'complete',flush=True)
    assert np.isfinite(err).all()
    np.save(out/'mse.private.npy',err)
    def result(v):
        mean,b,ab=v.mean(0)
        return dict(mean_mse=mean,B_mse=b,AB_mse=ab,B_E_pct=100*(1-b/mean),AB_E_pct=100*(1-ab/mean),delta_pp=100*(b-ab)/mean)
    overall=result(err.mean(1));directions={f'{a}->{b}':result(err[:,k]) for k,(a,b) in enumerate(pairs)}
    boot=np.random.default_rng(11).integers(0,len(tune),size=(10000,len(tune)))
    d,b,ab=err.mean(1)[boot].mean(1).T
    overall['paired95_pp']=np.percentile(100*(b-ab)/d,[2.5,97.5]).tolist()
    save(out/'results.json',{'overall':overall,'directions':directions,'k':64,'fit_n':1433,'precheck_n':160,
        'decision':'pause' if overall['delta_pp']<=0 else 'positive_precheck','sha256_private_errors':sha(out/'mse.private.npy'),
        'gate_sha256':sha(out/'gate.json')})

if __name__=='__main__':
    out=Path(sys.argv[2])
    {'gate':validate,'pca':evaluate}[sys.argv[1]](out)
