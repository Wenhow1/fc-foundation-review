"""Prespecified linear readouts along one active-initialized HCP trajectory."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from abide_stage_probes import source_matrix,fingerprint
from classify_abide_people5 import fit,fold_metrics,paired_interval,summarize
from encode_abide_people5 import csv_rows
from frozen_glasser_random import model_hash
from hcp_linear_probe import fit_fold, metric, nuisance
from fcfoundation.network_features import NetworkGPS,augmented_graph,membership
from fcfoundation.training import seed_all,atomic_json

TASKS=('A01_cognition','A01_sex','A02_age','A02_sex')


def read(p):
    return json.loads(p.read_text())


def run(out, epoch, action):
    root=out.parent
    cfg=read(out/'configs/glasser_epoch10.json')
    assert epoch in cfg['read_epochs']
    anchor=root/'downstream_anchor_20261111'
    abide=root/'abide_fusion_people5_20261111'
    folder=out/f'probe_{epoch:03d}'
    folder.mkdir(exist_ok=True)
    cp=out/'hcp'/f'epoch_{epoch:03d}.pt'
    cfg_hcp=read(anchor/'downstream_hcp.json')
    table=out/'configs/glasser_cabnp/cortical_rows.tsv'
    assert fingerprint(table)==cfg['mapping']
    assert fingerprint(abide/'folds.private.json')==cfg['abide_split']
    receipts=read(anchor/'receipt.json')
    for n in ('people.private.json','folds.private.json','downstream_hcp.json'):
        assert fingerprint(anchor/n)==receipts[n]
    pop=read(anchor/'people.private.json')
    folds=read(anchor/'folds.private.json')
    rs=[r for r in read(abide/'folds.private.json') if len(r['views'])==5]
    y=np.array([r['y'] for r in rs]); f=np.array([r['fold'] for r in rs])
    assert len(rs)==436 and y.sum()==206 and len(pop)==1740
    tasks=read(out/'probe_tasks.json') if (out/'probe_tasks.json').exists() else list(TASKS)
    if action in ('ABIDE','HCP'):
        seed_all(cfg['seed'])
        model=NetworkGPS(**read(root/'stage1_scale_20261111/run/protocol.json')['config']['model'])
        ck=torch.load(cp,map_location='cpu',weights_only=False)
        assert ck['epoch']==epoch
        model.load_state_dict(ck['model']);model.eval().requires_grad_(False)
        if epoch==0:
            assert model_hash(model)==read(root/'glasser_frozen_random_436_20261111/seed_11.json')['before_after_model_hash']
        else:
            assert ck['history'][-1]['optimizer_steps']==1668
        n=360 if action=='ABIDE' else 379
        row_key='ABIDE_row_1based' if action=='ABIDE' else 'HCP_row_1based'
        g=membership(table,row_key,n)
        if action=='HCP':
            with table.open() as h:
                import csv
                order=[int(r[row_key])-1 for r in csv.DictReader(h,delimiter='\t')]
            d=torch.load(root/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False)
            fc_by_key={tuple(s['subject_key']):next(v['fc'] for v in s['views'] if v['atlas_id']=='GlasserFreesurfer') for part in ('train','validation') for s in d[part]}
            assert set(fc_by_key)=={tuple(r[:2]) for r in pop}
            matrices=(fc_by_key[tuple(r[:2])] for r in pop)
        else:
            order=list(range(360))
            index=root/'abide_person_inventory_20261111/usable_views.private.csv'
            assert fingerprint(index)==read(abide/'freeze.json')['view_index']
            sources={r['SUB_ID']:r for r in csv_rows(index) if r['atlas']=='Glasser360'}
            banks={}
            matrices=(torch.from_numpy(source_matrix(sources[r['id']],360,banks)) for r in rs)
        mask=torch.zeros(n,n,dtype=torch.bool)
        feat=np.empty((len(rs) if action=='ABIDE' else len(pop),360*32),np.float32)
        with torch.inference_mode():
            for i,fc in enumerate(matrices):
                graph=Batch.from_data_list([augmented_graph(fc,mask,g)])
                feat[i]=model.encode(graph)[order].numpy().reshape(-1)
        assert np.isfinite(feat).all()
        np.save(folder/f'{action}.features.private.npy',feat)
        print(epoch,action,'encoded',len(feat),flush=True)
    elif action=='abide_fit':
        x=np.load(folder/'ABIDE.features.private.npy').astype(float)[None]
        p=fit(x,y,f,1.0)
        if epoch==0:
            with np.load(root/'glasser_frozen_random_436_20261111/seed_11.private.npz') as z:
                np.testing.assert_allclose(p[0],z['true'],atol=1e-9,rtol=0)
        np.save(folder/'ABIDE.oof.private.npy',p)
        scores=fold_metrics(p,y,f,.5)
        zero=np.load(out/'probe_000/ABIDE.oof.private.npy')
        zero_scores=fold_metrics(zero,y,f,.5)
        bootstrap={'bootstrap_seed':7711,'bootstrap_draws':2000}
        atomic_json(folder/'abide.json',{'n':len(y),'mean':summarize(scores.mean((0,1))),
                    'by_fold':scores[0].tolist(),'vs_zero':summarize((scores-zero_scores).mean((0,1))),
                    'paired_AUROC_interval':paired_interval(y,f,p,zero,bootstrap)})
    elif action in TASKS:
        x=np.load(folder/'HCP.features.private.npy',mmap_mode='r')
        spec=folds[action];ix=spec['ix'];rows=[pop[i] for i in ix]
        cohort,task=action.split('_')
        cov=nuisance(rows,cohort,task)
        target=np.asarray([{'cognition':r[4],'age':r[3],'sex':int(r[2]=='F')}[task] for r in rows],dtype=float)
        x=x[ix].astype(float)
        oof=np.empty((len(spec['fold']),2,len(rows)))
        scores=[]
        for j,labels in enumerate(spec['fold']):
            fold=np.array(labels);rep=[]
            for k in range(5):
                tr,te=np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
                actual,p=fit_fold(x,target,cov,tr,te,task,cfg_hcp,False)
                oof[j,0,te]=actual;oof[j,1,te]=p
                rep.append(metric(actual,p,task))
            scores.append(rep)
        assert np.isfinite(oof).all()
        np.save(folder/f'{action}.oof.private.npy',oof)
        mean={k:float(np.mean([m[k] for rep in scores for m in rep])) for k in scores[0][0]}
        atomic_json(folder/f'{action}.json',{'n':len(rows),'mean':mean,'by_repeat_and_fold':scores})
    elif action=='verify':
        # Independent replay from the stored person-aligned out-of-fold values and prior locks.
        p=np.load(folder/'ABIDE.oof.private.npy')
        assert read(folder/'abide.json')['mean']==summarize(fold_metrics(p,y,f,.5).mean((0,1)))
        endpoints={}
        for name in tasks:
            spec=folds[name]; rec=read(folder/f'{name}.json')
            vals=np.load(folder/f'{name}.oof.private.npy')
            for i,labels in enumerate(spec['fold']):
                for k in range(5):
                    loc=np.array(labels)==k
                    assert metric(vals[i,0,loc],vals[i,1,loc],name.split('_')[1])==rec['by_repeat_and_fold'][i][k]
            endpoints[name]=rec['mean']
        ck=torch.load(cp,map_location='cpu',weights_only=False)
        if epoch:
            assert ck['epoch']==epoch and len(ck['history'])==epoch
            assert all(v['optimizer_steps']==1668 for v in ck['history'])
            mse=ck['history'][-1]['validation']['mse']
        else:
            mse=None
        atomic_json(folder/'verified.json',{'epoch':epoch,'checkpoint_sha256':fingerprint(cp),
            'model_updates':1668*epoch,'hcp_validation_MSE':mse,'hcp':endpoints,'ABIDE':read(folder/'abide.json'),
            'protocol_sha256':fingerprint(out/'configs/glasser_epoch10.json'),'abide_split':cfg['abide_split'],
            'HCP_folds':receipts['folds.private.json'],'readout':'360 cortical ROI-major x32','independent_metric_replay':True})
        print(epoch,'all probes verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('epoch',type=int);p.add_argument('action',choices=['ABIDE','HCP','abide_fit',*TASKS,'verify'])
    a=p.parse_args();run(a.run.resolve(),a.epoch,a.action)
