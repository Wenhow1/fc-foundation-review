"""Paired inference on the preregistered REST2 endpoint; export aggregates only."""
import sys
from pathlib import Path
import numpy as np
from fusion_common import NODES,read,save,sha
from fusion_network_run import DIRECTIONS
from fusion_final_controls import NAMES

COND=('mean','A','B','AB')
CONTRASTS={'transfer_vs_geometry':('A','geom_A'),'transfer_vs_joint_PCA':('A','pca_A'),
           'transfer_vs_old':('A','old_A_to_B'),'fusion_vs_B':('AB','B'),'fusion_vs_joint_PCA':('AB','pca_AB')}


def summarize(arrays,counts):
    mu=arrays['mean'];assert np.all(mu>0)
    mean={k:float(v.mean()) for k,v in arrays.items()}
    explained={k:100*(1-v/mean['mean']) for k,v in mean.items()}
    delta={}
    for name,(a,b) in CONTRASTS.items():
        diff=arrays[b]-arrays[a]
        # Every draw carries all views and conditions of the same person.
        boot=100*(counts@diff)/(counts@mu)
        delta[name]=[100*diff.mean()/mu.mean(),*np.quantile(boot,[.025,.975]).tolist()]
    return {'MSE':mean,'E_pct':explained,'point_lo_hi_pp':delta}


def decision(e,comparisons):
    if e<=0 or any(row[0]<=0 for row in comparisons):return 'not_met'
    if all(row[1]>0 for row in comparisons):return 'passed'
    return 'inconclusive'


def report(out):
    lock=read(out/'K_lock.json');result={'selection':{k:read(out/f'K{k}/selection.json') for k in (48,80,112)},
        'lock':lock,'linear_gate':read(out/'execution.json')['linear_sha256']}
    scores={k:result['selection'][k]['criterion'] for k in result['selection']}
    assert min(k for k in scores if max(scores.values())-scores[k]<=.10)==lock['selected']
    runinfo={}
    for run in ('K48','K80','K112','final_main','final_mild'):
        import torch
        folder=out/run
        last=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        num=1593 if run.startswith('final') else 1433
        assert last['epoch']==10 and [r['updates'] for r in last['history']]==[num]*10
        runinfo[run]={'updates':num*10,'checkpoints':{p.name:sha(p) for p in [folder/'epoch_005.pt',folder/'epoch_010.pt',folder/'last.pt']},
                      'order':[r['order'] for r in last['history']]}
    assert runinfo['K48']['order']==runinfo['K80']['order']==runinfo['K112']['order']
    assert runinfo['final_main']['order']==runinfo['final_mild']['order']
    result['runs']=runinfo
    raw_draws=np.random.default_rng(11).integers(0,72,(10000,72))
    counts=np.asarray([np.bincount(row,minlength=72) for row in raw_draws],dtype=float)
    for arm in ('main','mild'):
        raw=np.load(out/f'{arm}_eval.private.npz');control=np.load(out/f'{arm}_controls.private.npz')
        net=raw['errors'];base=control['errors'];np.testing.assert_allclose(net[:,:,:,0],base[:,:,:,0],atol=1e-12,rtol=0)
        assert np.isfinite(net).all() and np.isfinite(base).all()
        sums=raw['strata'];stats={}
        for j,name in enumerate(('cortex','deep','cerebellum','brainstem','no_visible_source_block','no_anatomical_source_block')):
            v=sums[:,:,j];valid=v[:,:,0]>0
            by={}
            for l,method in enumerate(COND):
                m=np.divide(v[:,:,l+1],v[:,:,0],out=np.full_like(v[:,:,0],np.nan),where=valid)
                ps=[m[:,i][valid[:,i]].mean() for i in range(20) if valid[:,i].any()]
                by[method]=float(np.mean(ps)) if ps else None
            stats[name]={'people_directions_with_edges':int(valid.sum()),'edge_count':int(v[:,:,0].sum()),
                         'E_pct':{k:100*(1-t/by['mean']) if t is not None else None for k,t in by.items()}}
        coverage=raw['coverage'];result[arm]={'tissue_and_support':stats,'coverage_by_atlas':{}}
        for n in NODES:
            c=coverage[coverage[:,1]==n];assert len(c)==72
            result[arm]['coverage_by_atlas'][n]={label:[float(np.min(c[:,j])),float(np.median(c[:,j])),float(np.max(c[:,j]))] for j,label in
               [(2,'score_edges'),(3,'masked_edges'),(4,'empty_visible_blocks'),(5,'isolated_nodes')]}
        for scope,l in [('hidden',0)]+([('both_visible',1)] if arm=='main' else []):
            data={k:base[:,:,l,j] for j,k in enumerate(NAMES)}
            data.update({k:net[:,:,l,j] for j,k in enumerate(COND)})
            def calc(js):
                return summarize({k:v[:,js].mean(1) for k,v in data.items()},counts)
            res={'overall':calc(list(range(20))),
                 'per_target':{n:calc([j for j,(_,b) in enumerate(DIRECTIONS) if b==n]) for n in NODES},
                 'directions':{f'{a}->{b}':calc([j]) for j,(a,b) in enumerate(DIRECTIONS)},
                 'geometry_fallback_fraction':float(control['geometry_fallback'][:,:,l].mean())}
            # Only A-only conversion belongs to the visible-edge secondary endpoint.
            if scope=='both_visible':
                for block in [res['overall'],*res['per_target'].values(),*res['directions'].values()]:
                    for key in ('MSE','E_pct'):
                        block[key]={n:v for n,v in block[key].items() if n in ('mean','A','geom_A','pca_A','old_A_to_B')}
                    block['point_lo_hi_pp']={n:v for n,v in block['point_lo_hi_pp'].items() if n.startswith('transfer')}
            result[arm][scope]=res
        o=result[arm]['hidden']['overall'];z=o['point_lo_hi_pp']
        result[arm]['transfer_decision']=decision(o['E_pct']['A'],[v for n,v in z.items() if n.startswith('transfer')])
        result[arm]['fusion_decision']=decision(o['E_pct']['AB'],[v for n,v in z.items() if n.startswith('fusion')])
    result['decision']='passed' if result['main']['transfer_decision']==result['main']['fusion_decision']=='passed' else ('not_met' if 'not_met' in (result['main']['transfer_decision'],result['main']['fusion_decision']) else 'inconclusive')
    result['private_sha256']={p.name:sha(p) for p in out.glob('*_*.private.npz') if '_eval.' in p.name or '_controls.' in p.name}
    save(out/'results.json',result)


if __name__=='__main__':report(Path(sys.argv[1]))
