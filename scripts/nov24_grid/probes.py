"""Frozen task-33 readout and same-person contrasts. All private predictions remain local."""
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np
R=Path('/root/autodl-tmp/fc');ROOT=R/'runs/nov24_grid';REF=R/'runs/task33_downstream'
TASKS=('asd','adhd','sz_cobre','sz_ucla','sz_pooled')
def read(p):return json.loads(p.read_text())
def emit(p,value):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));os.replace(tmp,p)
def extract(arm,t):
    import torch
    import grid_extract as ex
    from train_grid import config
    p=ROOT/arm/'train';path=p/'epoch_020.pt'
    c=torch.load(path,map_location='cpu',weights_only=False);h=read(p/'epochs.json')['history']
    assert len(h)==len(c['history'])==20 and c['config']==config(arm)
    n=read(p/'metadata.json')['people'];assert c['step']==20*n
    np.testing.assert_array_equal(h[-1]['hcp']['E'],c['history'][-1]['hcp']['E'])
    ex.extract_checked(arm,t,False,path,c['config'],c,ROOT)
def probe(arm,t):
    sys.path.insert(0,str(REF/'code'))
    import classify as c
    c.BASE=ROOT;c.fit(arm,t)

def reconstruction(arm):
    d=ROOT/arm/'train';records=read(d/'epochs.json')['history'];meta=read(d/'metadata.json')
    rows=[dict(epoch=r['epoch'],REST1=r['hcp']['E'][0],REST2=r['hcp']['E'][1],overall217=r['v21']['all']['E'],
               alarms=len(r['alerts']),seconds=r['seconds']) for r in records]
    assert len(rows)==20 and rows[-1]['epoch']==20
    result=dict(arm=arm,**meta,epochs=rows)
    if arm=='G3':
        data=R/'data';src=data/'task18_preflight_673aac7/private'
        den=np.load(data/'gps_baseline_v1_gpu_20261117/hcp_errors.private.npy')[:,:,0,:].mean(1)
        a=d/'e20';b=R/'runs/atlas_mask_screen/private_refs/task32/S2/e20'
        h=(np.load(b/'e20.private.npy')-np.load(a/'e20.private.npy')).mean(1)
        idx=read(data/'task21_scale/v21/index.private.json');refs=read(src/'v2_baselines.private.json')
        refs.update(read(data/'task21_scale/v21/new_baselines.private.json'))
        pos=0;means=[];ds=[];delta=np.load(b/'internal.private.npy')-np.load(a/'internal.private.npy')
        for r in idx:
            if r['split']=='validation':
                aa=r['atlases']+(['AAL116sphere'] if 'additional' in r else [])
                means.append(delta[pos:pos+len(aa)].mean());pos+=len(aa)
                ds.append(np.mean([refs['|'.join((r['dataset'],r['id'],s))][0] for s in aa]))
        assert pos==len(delta)==672 and len(means)==217
        paired={}
        for name,x,y in [('REST1',h[:,0],den[:,0]),('REST2',h[:,1],den[:,1]),('overall217',np.array(means),np.array(ds))]:
            ix=np.random.default_rng(11).integers(len(x),size=(10000,len(x)))
            paired[name]=[float(100*x.mean()/y.mean()),*np.quantile(100*x[ix].mean(1)/y[ix].mean(1),[.025,.975]).tolist()]
        result['G3_minus_V4_S2_pp']=paired
    return result

def score(arm):
    sys.path.insert(0,str(REF/'code'));import classify as c
    r=reconstruction(arm);r['probes']={}
    for t in TASKS:
        _,people,folds,views=c.data(t);del views
        y=np.array([p['y'] for p in people]);w=c.weights(len(y));arrays={}
        for label,b in [('model',ROOT/'private'/arm/t),('reference',REF/'private/V4_11'/t)]:
            p=np.full(len(y),np.nan);cls=np.zeros(len(y),bool)
            for i,te in enumerate(folds):
                tr=np.setdiff1d(np.arange(len(y)),te)
                with np.load(b/f'fold{i}.npz') as z:
                    np.testing.assert_array_equal(z['te'],te);np.testing.assert_array_equal(z['tr'],tr)
                    p[te]=z['test'];cls[te]=p[te]>=c.youden(y[tr],z['inner'])
            assert np.isfinite(p).all()
            arrays[label]=c.measure(y,p,cls,w)[0]
        v=arrays['model'][:,0];diff=v-arrays['reference'][:,0]
        r['probes'][t]=dict(AUROC=float(v[0]),interval=np.quantile(v[1:],[.025,.975]).tolist(),
            delta=float(diff[0]),paired_interval=np.quantile(diff[1:],[.025,.975]).tolist())
    ps=list(r['probes'].values())
    r['mean_AUROC']=float(np.mean([v['AUROC'] for v in ps]))
    if arm=='G3':
        r['mean_gain']=float(np.mean([v['delta'] for v in ps]));r['wins']=sum(v['paired_interval'][0]>0 for v in ps)
        r['suggest_confirm']=bool(r['mean_gain']>0 and r['wins']>=2)
    emit(ROOT/'reports'/(arm+'.json'),r)


if __name__=='__main__':
    act,arm,*ts=sys.argv[1:]
    if act=='extract':extract(arm,ts[0])
    elif act=='fit':probe(arm,ts[0])
    elif act=='recon':emit(ROOT/'reports'/(arm+'_recon.json'),reconstruction(arm))
    else:score(arm)
