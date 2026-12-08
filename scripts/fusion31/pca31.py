"""Only the intersection of signed HCP training candidates is indexed in either scan."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from fusion_linear_preflight import coefficients
from fusion_common import NODES,read,save,sha

def main(root,out):
    base=root/'fusion_linear_b678ce9';meta=read(base/'input_receipt.json');sp=read(base/'split.private.json')
    assert sha(base/'split.private.json')==meta['split_sha256']
    idx=root/'task21_scale/v21/index.private.json'
    assert sha(idx)==read(idx.parent/'receipt.json')['files'][idx.name]
    allowed={('A01' if r['dataset']=='HCP-YA' else 'A02',r['id']) for r in read(idx) if r['split']=='train' and r['dataset'] in ('HCP-YA','HCP-Aging')}
    x={n:np.load(base/f'rest1_{n}.private.npy',mmap_mode='r') for n in NODES}
    y={n:np.load(base/f'rest2_{n}.private.npy',mmap_mode='r') for n in NODES}
    geo=np.load(base/'geometry.npz');groups=[];errs=[];direct=[];oset=np.load(out/'direct.npz')
    sizes=dict(zip(NODES,['Schaefer116','BN246','Gordon349','Glasser379','Schaefer416']))
    positions={i:j for j,i in enumerate(sp['tune'])}
    assert all(len(z)==len(positions) for z in y.values())
    # Evaluate the direct-support denominator before fitting any latent basis.
    for c,ds in [('A01','HCP-YA'),('A02','HCP-Aging')]:
        for q in range(4):
            for n in NODES:
                score=geo[f'score_{c}_{n}_{q}'];target=np.triu_indices(n,1)
                for b in NODES:
                    if b==n:continue
                    w=oset[f'{ds}/{sizes[n]}|{ds}/{sizes[b]}'];vb=np.zeros((b,b))
                    tri=np.triu_indices(b,1);vb[tri]=geo[f'visible_{c}_{b}_{q}'];vb+=vb.T.copy()
                    assert np.max((w@vb@w.T)[target][score])==0
    save(out/'gate4.json',dict(passed=True,scored_edges_with_visible_source=0,fallback_fraction=1.,self_minus_deranged_pp=0.))
    for c in ['A01','A02']:
        def ids(split):return np.array([i for i in sp[split] if sp['keys'][i][0]==c and tuple(sp['keys'][i]) in allowed])
        fit,test=ids('fit'),ids('tune');assert len(fit)>64 and len(test)>1 and not set(fit)&set(test)
        means={};gram=np.zeros((len(fit),len(fit)))
        for n in NODES:
            z=x[n][fit].astype(float);means[n]=z.mean(0);z-=means[n];gram+=z@z.T
        vals,u=eigh(gram,subset_by_index=(len(fit)-64,len(fit)-1));assert vals[0]>0
        basis={n:(x[n][fit]-means[n]).T@(u/np.sqrt(vals)) for n in NODES}
        for q in range(4):
            who=np.array([i for i in test if sp['quadrants'][str(i)]==q]);assert len(who)>1
            vis={n:geo[f'visible_{c}_{n}_{q}'] for n in NODES}
            data={n:x[n][who][:,vis[n]]-means[n][vis[n]] for n in NODES}
            joint=coefficients(basis,[data[n] for n in NODES],vis,NODES)
            for n in NODES:
                score=geo[f'score_{c}_{n}_{q}'];single=coefficients(basis,[data[n]],vis,[n])
                val=y[n][[positions[int(i)] for i in who]][:,score]-means[n][score]
                # Check actual transported support. Its zero denominator forces exactly the
                # same training mean for self and a cyclically deranged other donor.
                target=np.triu_indices(n,1);ds='HCP-YA' if c=='A01' else 'HCP-Aging'
                for b in NODES:
                    if b==n:continue
                    o=oset[f'{ds}/{sizes[n]}|{ds}/{sizes[b]}'];vb=np.zeros((b,b));tri=np.triu_indices(b,1);vb[tri]=vis[b];vb+=vb.T.copy()
                    assert np.max((o@vb@o.T)[target][score])==0
                base_loss=(val**2).mean(1);direct.extend(base_loss.tolist())
                errors=[base_loss]+[((val-beta@basis[n][score].T)**2).mean(1) for beta in (single,joint)]
                errs.extend(np.stack(errors,1).tolist())
        groups.append(dict(cohort=c,fit=len(fit),precheck=len(test)))
    b,a,ab=np.mean(errs,0);gain=float(100*(a-ab)/b)
    save(out/'pca.json',dict(passed=gain>0,pca_gain_pp=gain,single_E=100*(1-a/b),joint_E=100*(1-ab/b),groups=groups,direct_self_E=0.,direct_other_E=0.,direct_fallback_fraction=1.,direct_mean_mse=np.mean(direct)))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
