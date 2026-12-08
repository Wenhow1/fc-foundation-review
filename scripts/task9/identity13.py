"""Fingerprint two independent scans using common AAL116 coverage for each atlas pair."""
import fcntl,sys,json
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent
T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from formal_bn import FormalBN
from school_v2_probes import make_model
from v2_model import V2,legacy,inputs
import design_rest2_72 as reg
from hcp_coordinate_holdout import FAMILIES
from continuation13 import ID_REPLICAS
from identity17 import ARMS as ID17
a,b,coords,*_=reg.inputs_and_reference(archive_root=D.parents[1]/'data',roster_root=D.parent/'task6/split-design')
keys=['HCP-Aging/'+str(x['subject_key'][1]) for x in a]
train=json.loads((T/'split-design/Clean.json').read_bytes())['people']
val=json.loads((T/'private/validation.json').read_bytes())
assert len(set(keys))==72 and not set(keys)&set(train)
base=T/'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1/epoch_020.pt'
out=D/'id13-v2';out.mkdir(exist_ok=True)
no_sim=('C2','C2-s12','C2-s13')
directional='--directional' in sys.argv
if directional:sys.argv.remove('--directional')
for tag in (sys.argv[1:] or ('raw','J1','B11','C2','C3','TV-B')):
    run_lock=(out/(tag+'.lock')).open('a')
    fcntl.flock(run_lock,fcntl.LOCK_EX)
    task17=tag in (*ID17,'C3ns-s11-half')
    identity=tag in ('ID1a','ID1b',*ID_REPLICAS)
    if identity:
        assert (D/'jobs'/tag/'train/done.json').is_file()
    dest=out/(tag+'.json')
    hit_file=out/(tag+'-hits.private.npz')
    if dest.exists() and hit_file.exists():
        with np.load(hit_file) as existing:
            if not directional or 'same_forward' in existing:
                run_lock.close()
                continue
    torch.manual_seed(11)
    model=V2('noSim') if tag in no_sim else make_model('pretrain-1L') if tag=='C3' else FormalBN('full','region')
    if identity:
        from identity_model import Identity
        model=Identity(depth=1 if tag=='ID1a-1L' else 2,hard_negatives=tag!='ID1-hard')
    if task17:
        from frozen_checkpoint import bind
        model,*_=bind(tag)
    elif tag not in ('raw','J1'):
        p=base if tag=='B11' else D.parents[1]/'handoff/power-1205/volatile-eval'/(tag+'.pt')
        if identity:p=D/'jobs'/tag/'train/epoch_020.pt'
        if tag=='C2-s12':p=Path('/dev/shm/fc-task9-eval/C2-s12.pt')
        if tag=='C2-s13':p=D/'jobs'/tag/'train/epoch_020.pt'
        checkpoint=torch.load(p,map_location='cpu',mmap=True,weights_only=False)
        assert checkpoint['epoch']==20
        if tag in no_sim:
            assert checkpoint['config']['arm']=='noSim'
            assert checkpoint['config']['seed']==dict(zip(no_sim,(11,12,13)))[tag]
        model.load_state_dict(checkpoint['model'])
    model.eval().requires_grad_(False)
    banks=[{},{}];support={};covered=[{},{}];signatures=[{},{}]
    with torch.inference_mode():
        for side,scan in enumerate((a,b)):
            for r in scan:
                for view in r['views']:
                    x=view['fc'];n=len(x);atlas=FAMILIES[n];cell='HCP-Aging/'+atlas
                    W=torch.from_numpy(np.load(legacy.BASE/'task5/a0/whole-AAL116-1'/(cell.replace('/','__')+'.npy'))).to(x.dtype)
                    support[atlas]=(W.sum(0)>0).numpy()
                    W=W/W.sum(0).clamp_min(torch.finfo(x.dtype).tiny)
                    view_input=inputs(cell,x,coords['A02',n]['true'],torch.zeros_like(x,dtype=torch.bool),None,False)
                    flags=view_input[2].x[:,-9:].numpy().astype(bool)
                    covered[side].setdefault(atlas,[]).append(bool(flags.all()))
                    signatures[side].setdefault(atlas,set()).add(hash(flags.tobytes()))
                    h=W.T@x@W if tag=='raw' else W.T@model.encode([view_input])[0]
                    banks[side].setdefault(atlas,[]).append(h.numpy())
    def scores(sim):
        if len(sim)<2:return None
        diag=np.diag(sim)
        # Fractional credit for exact ties avoids order-dependent subject identification.
        def top(z):
            winners=z==z.max(1,keepdims=True)
            return np.mean(winners.diagonal()/winners.sum(1))
        return dict(forward=top(sim),reverse=top(sim.T),top1=(top(sim)+top(sim.T))/2,
                    gap=float(diag.mean()-sim[~np.eye(len(sim),dtype=bool)].mean()))
    records=[]
    hits={mode+suffix:[] for mode in ('same','cross') for suffix in ('','_forward','_reverse')}
    for g,v in banks[0].items():
        for h,w in banks[1].items():
            ok=support[g]&support[h]
            def norm(rows):
                mat=np.array(rows)[:,ok]
                if tag=='raw':
                    mat=mat[:,:,ok];ii,jj=np.triu_indices(ok.sum(),1);mat=mat[:,ii,jj]
                else:mat=mat.mean(1)
                return mat/np.linalg.norm(mat,axis=1,keepdims=True)
            sim=norm(v)@norm(w).T
            assert np.isfinite(sim).all()
            mode='same' if g==h else 'cross'
            def credit(z):
                winners=z==z.max(1,keepdims=True)
                return winners.diagonal()/winners.sum(1)
            forward=credit(sim)
            reverse=credit(sim.T)
            hits[mode].append((forward+reverse)/2)
            hits[mode+'_forward'].append(forward)
            hits[mode+'_reverse'].append(reverse)
            ids=np.flatnonzero(np.asarray(covered[0][g]) & covered[1][h])
            records.append(dict(query=g,gallery=h,full_n=len(ids),all=scores(sim),full=scores(sim[np.ix_(ids,ids)])))
    res=dict(n=72,overlap_191=len(set(val)&set(keys)),overlap_train=0,pairs=records,
             distinct_coverage_patterns={g:[len(sig[g]) for sig in signatures] for g in support})
    for mode in ('same','cross'):
        selected=[r for r in records if (r['query']==r['gallery'])==(mode=='same')]
        res[mode]={}
        for pop in ('all','full'):
            scores_list=[r[pop] for r in selected if r[pop] is not None]
            res[mode][pop]={k:np.mean([r[k] for r in scores_list]) for k in ('forward','reverse','top1','gap')} if scores_list else None
    tmp_hits=hit_file.with_suffix('.tmp.npz')
    np.savez(tmp_hits,keys=np.array(keys),**{k:np.mean(v,axis=0) for k,v in hits.items()})
    tmp_hits.replace(hit_file)
    res['identity_paired']={}
    for ref in ('B11','C2','C2-s12','C2-s13','ID1a'):
        file=out/(ref+'-hits.private.npz')
        if ref==tag or not file.exists():continue
        with np.load(file) as controls:
            assert np.array_equal(controls['keys'],keys)
            indices=np.random.default_rng(11).integers(0,72,(2000,72))
            res['identity_paired'][ref]={}
            for k in hits:
                if k not in controls:continue
                dif=np.mean(hits[k],axis=0)-controls[k]
                res['identity_paired'][ref][k]=[float(dif.mean()),*np.quantile(dif[indices].mean(1),[.025,.975])]
            overall=(np.mean(hits['same'],axis=0)-controls['same']
                     +4*(np.mean(hits['cross'],axis=0)-controls['cross']))/5
            res['identity_paired'][ref]['overall']=[float(overall.mean()),*np.quantile(overall[indices].mean(1),[.025,.975])]
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(res));tmp.replace(dest)
    run_lock.close()
