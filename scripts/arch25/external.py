"""Frozen evaluation on the school host; no tuning on external subjects."""
import csv,hashlib,json,os,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import engine as e
from stable_gps import configure_encoder
from fcfoundation.training import digest
from fcfoundation.data import validate_fc
from hcp_coordinate_holdout import make_mask,coordinates,FAMILIES
from cache_stage3 import audited_views
from cross_scan_pair import labels
from hcp_mask_completion import pca,projections
BASE=Path(os.environ['FC_DATA_ROOT']);D=BASE/'sealed1125'
STORE=Path('/data/data_repo/FC_dataset');MODELS=[f'{family}_{seed}' for family in ('constant','S2') for seed in (11,12,13)]
HASHES=['77fe307fa7c43475ca662458e5d4bd0a6199689bc7d49b0d8390542fe09310ae','d4fad134db3e06d8e12c2837f0a2470012101857f2e20d4499056b468afb4736','c1f0b6a5001e07112e63f9b0a6b708973ba0496a3ea9a584cf450d82f8f2af59','bef9ad82aa67ae7cdee8003bd1f0f207d35450237fb49abeadda3a4ed1918f32','af1ae7ef10a368cac923df6a00f7e388df7077c9d8f1ad518186456bf39f8218','f1170779f5ce193f0a95b98b3a88f4d33428dbc9bff2411cbe97a4bef260a5e5']
def table(name):
    with (D/'code'/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def model(name):
    path=D/'ckpt'/(name+'.pt')
    assert e.sha(path)==HASHES[MODELS.index(name)]
    ck=torch.load(path,map_location='cpu',weights_only=False)
    c=ck['config'];assert ck['step']==82260 and c['variant']=='V4' and not c['shuffle_all'] and c['seed']==int(name[-2:])
    m=e.build_model(c)
    if name.startswith('S2'):configure_encoder(m.encoder,qk_norm=True)
    m.load_state_dict(ck['model']);return c,m.eval()
def nyu():
    raw=STORE/'ADHD-200/fmri/raw';rows=table('adhd_200_216.tsv')
    assert len(rows)==len(set(r['participant_id'] for r in rows))==216
    assert e.sha(raw/'PowerVoxMNI.txt')=='d5423db689e0baf7eacf2a74fe91369fc78ed5252ce6456e1e4a61ec339b49bb'
    data=BASE/'coordinate_v2_task17/revision-6ibr87eg'
    ref=next(r for r in e.read(data/'index.private.json') if r['dataset']=='ADHD-200' and 'Power264' in r['atlases'])
    assert e.sha(data/ref['cache'])==ref['sha256']
    xyz=torch.from_numpy(np.load(data/ref['cache'])['xyz_Power264'])
    records=[];runs=[]
    for r in rows:
        assert r['site']=='NYU'
        paths=sorted((raw/'Processed_ADHD_Power').glob(r['file_id']+'_session_*_rest_*_power_TS.npy'))
        assert paths
        path=paths[0];ts=np.load(path)
        if ts.shape[0]!=264:ts=ts.T
        assert ts.shape[0]==264 and np.isfinite(ts).all()
        arr=np.corrcoef(ts);np.fill_diagonal(arr,0)
        assert np.isfinite(arr).all()
        records.append((int(r['dx_code'])!=0,torch.from_numpy(arr.astype('float32'))))
        runs.append(path.name)
    e.dump(D/'results/nyu_inputs.json',dict(n=len(rows),run_sha256=hashlib.sha256('\n'.join(runs).encode()).hexdigest(),coordinates_sha256=e.sha(raw/'PowerVoxMNI.txt')))
    y=np.array([v for v,_ in records],dtype=int)
    for name in ['raw',*MODELS]:
        output=D/'results'/('nyu_'+name+'.json')
        ba_file=D/'results'/('nyuba_'+name+'.json')
        if output.exists() and (ba_file.exists() or sys.argv[1]!='nyu_all_metrics'):continue
        file=D/'heads'/('adhd-'+name+'.npz')
        if not file.exists():continue
        if name!='raw':c,m=model(name)
        z=np.load(file);ps=[]
        for _,fc in records:
            if name=='raw':feat=fc.numpy()[np.triu_indices(264,1)]
            else:
                g=e.graph(c,'ADHD-200/Power264',fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
                feat=embedding(m,g)
            ps.append(float(expit(feat@z['weight']+z['bias'])))
        ps=np.array(ps);cl=ps>=z['cut'];rng=np.random.default_rng(11)
        metrics=[]
        for ii in [np.arange(len(y)),*rng.integers(len(y),size=(2000,len(y)))]:
            t=y[ii];h=cl[ii]
            if len(np.unique(t))==2:metrics.append([roc_auc_score(t,ps[ii]),np.mean(t==h),h[t==1].mean(),1-h[t==0].mean()])
        scores=np.asarray(metrics)
        ba=scores[:,2:].mean(axis=1)
        e.dump(ba_file,dict(n=len(y),BA=float(ba[0]),interval=np.quantile(ba[1:],[.025,.975]).tolist(),head_sha256=e.sha(file)))
        if output.exists():
            np.testing.assert_allclose(e.read(output)['estimate'],metrics[0],rtol=0,atol=1.e-10)
            continue
        e.dump(output,dict(n=len(y),metrics=['AUROC','ACC','sensitivity','specificity'],estimate=metrics[0],interval=np.quantile(metrics[1:],[.025,.975],axis=0).T.tolist(),valid=len(metrics)-1,head_sha256=e.sha(file)))
def embedding(m,g):
    # model23.encode_view calls the original two-branch input's narrow forward; use native readout.
    class SelfPair(torch.nn.Module):
        def forward(self,x):return x.chunk(3,dim=-1)[0]*.5
    m.encoder.decoder=SelfPair()
    return m(g,torch.arange(len(g.fine.x)).expand(2,-1)).numpy().reshape(-1)
def hcp():
    cfg=e.read(BASE/'stage3_fusion_20261111/configs/stage3_fusion.json')
    split=e.read(BASE/'stage1_scale_20261111/run/split.private.json')
    assert digest(split)==cfg['split_sha256']
    test=sorted(map(tuple,split['test']));assert len(test)==len(set(test))==73 and set(test).isdisjoint(map(tuple,split['train']+split['validation']))
    cache=torch.load(BASE/'stage4_ofat_20261111/fc.private.pt',weights_only=False,mmap=True)
    dev=cache['validation'][0];refkey=tuple(dev['subject_key'])
    scans=audited_views(BASE/'hcp_qc_20261110/reports/matrix_checks.jsonl',set(test)|{refkey})
    coords=coordinates(e.w.T10);inputs={};mask_hash=hashlib.sha256()
    for key in test:
        ds=scans[key];rest1,rest2=[next(v for k,v in ds.items() if Path(k).name==phase) for phase in ('rfMRI_REST1','rfMRI_REST2')]
        assert sorted(rest1)==sorted(rest2)==sorted(FAMILIES)
        for n,family in FAMILIES.items():
            r,s=rest1[n],rest2[n];atlas=r['atlas']
            assert atlas==s['atlas'] and labels(r)==labels(s)==labels(scans[refkey][dev['scan_directory']][n])
            x,y=[torch.from_numpy(np.loadtxt(v['txt_path'],dtype=np.float32)) for v in (r,s)]
            for a in (x,y):validate_fc(a.numpy(),n)
            mask=make_mask({'subject_key':list(key)},{'atlas_id':atlas,'fc':x},'validation',0)
            mask_hash.update(mask.numpy().tobytes());inputs.setdefault(n,[]).append((atlas,x,y,mask))
    maskdigest=mask_hash.hexdigest()
    anchors=D/'private/hcp_baselines.npz'
    if not anchors.exists():
        errs=[]
        for n,items in inputs.items():
            atlas=items[0][0];i,j=np.triu_indices(n,1)
            x=np.stack([v['fc'].numpy()[i,j] for r in cache['train'] for v in r['views'] if v['atlas_id']==atlas]).astype(float)
            mean,basis=pca(x);del x
            block=[]
            for _,f,s,mk in items:
                mask=mk.numpy()[i,j];f=f.numpy()[i,j];s=s.numpy()[i,j]
                pred=next(projections(~mask,f[~mask],mean,basis,(64,)))
                block.append([[np.square(v-t[mask]).mean() for t in (f,s)] for v in (mean[mask],pred)])
            errs.append(block)
        np.savez(anchors,errors=errs,mask=maskdigest)
    z=np.load(anchors);assert str(z['mask'])==maskdigest
    means=z['errors'].mean((0,1))
    e.dump(D/'results/hcp_baselines.json',dict(n=73,atlases=5,mask_sha256=maskdigest,order=['REST1','REST2'],group_mean_MSE=means[0].tolist(),PCA_MSE=means[1].tolist(),PCA_E=(100*(1-means[1]/means[0])).tolist()))
    for name in MODELS:
        dest=D/'results'/('hcp_'+name+'.json')
        if dest.exists():continue
        c,m=model(name);errors=[]
        for n,items in inputs.items():
            for _,f,s,mk in items:
                g=e.graph(c,'HCP-Aging/'+FAMILIES[n],f,mk,coords['A02',n]['true'])
                ij=mk.triu(1).nonzero().T;pred=m(g,ij).double()
                errors.append([float((pred-t[tuple(ij)].double()).square().mean()) for t in (f,s)])
        mse=np.mean(errors,axis=0);e.dump(dest,dict(n=73,order=['REST1','REST2'],MSE=mse.tolist(),E=(100*(1-mse/means[0])).tolist(),mask_sha256=maskdigest))
if __name__=='__main__':
    os.umask(0o077);torch.set_num_threads(1)
    with torch.inference_mode():{'nyu':nyu,'nyu_all_metrics':nyu,'hcp':hcp}[sys.argv[1]]()
