"""Compare the single Glasser input change against archived matched ABIDE predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from abide_stage_probes import source_matrix, fingerprint
from encode_abide_people5 import csv_rows
from classify_abide_people5 import fit, fold_metrics, paired_interval, summarize
from fcfoundation.network_features import NetworkGPS, augmented_graph, membership
from fcfoundation.training import seed_all


def run_probe(out, verify, alternative=None):
    root=out.parent
    run=root/'abide_fusion_people5_20261111'
    cfg=json.loads((out/'configs/glasser_cabnp/experiment.json').read_text())
    freeze=json.loads((run/'freeze.json').read_text())
    assert fingerprint(run/'folds.private.json')==freeze['split_sha256']==cfg['split_sha256']
    rows=[r for r in json.loads((run/'folds.private.json').read_text()) if len(r['views'])==5]
    y=np.array([r['y'] for r in rows]); folds=np.array([r['fold'] for r in rows])
    ids=[r['id'] for r in rows]
    sig=hashlib.sha256(json.dumps(list(zip(ids,folds.tolist()))).encode()).hexdigest()
    original=json.loads((run/'ordered_nodes_436/Glasser360.json').read_text())
    assert len(set(ids))==len(rows)==436 and y.sum()==206 and sig==original['subject_fold_sha256']
    index=root/'abide_person_inventory_20261111/usable_views.private.csv'
    assert freeze['view_index']==fingerprint(index)
    sources={r['SUB_ID']:r for r in csv_rows(index) if r['atlas']=='Glasser360'}
    base=root/'stage1_scale_20261111/run'
    oldcfg=json.loads((base/'protocol.json').read_text())['config']
    new_context=json.loads((out/'hcp/context.json').read_text())
    old_context=json.loads((base/'context.json').read_text())
    assert all(new_context[k]==old_context[k] for k in ('config','train_data_sha256','validation_data_sha256'))
    ck=torch.load(out/'hcp/last.pt',weights_only=False,map_location='cpu')
    old_ck=torch.load(base/'last.pt',weights_only=False,map_location='cpu')
    assert ck['epoch']==old_ck['epoch']==1
    assert ck['validation_mask_sha256']==old_ck['validation_mask_sha256']
    history=ck['history'][0]
    assert history['optimizer_steps']==old_ck['history'][0]['optimizer_steps']==1668
    assert torch.linalg.norm(ck['model']['input.weight'][:,5:]).item()>0
    table=out/'configs/glasser_cabnp/cortical_rows.tsv'
    assert fingerprint(table)==new_context['provenance']['row_map_sha256']
    spatial=json.loads((out/'cohort_spatial.json').read_text())
    sample_audit=json.loads((out/'spatial_summary.json').read_text())
    assert spatial['count']==436 and sample_audit['independent_mapping_agree']==360
    assert all(r['identity_best']>=340 for r in sample_audit['group_summary'])
    if alternative:
        cohort_full=json.loads((out/'cohort_full_spatial.json').read_text())
        assert cohort_full['count']==436
    # Preserve the identity order as the independently inferred primary analysis. Alternative
    # assignments come only from unlabeled, whole-cohort spatial matching.
    pairs=[] if alternative is None else cohort_full[alternative]['nonidentity_pairs_1based']
    suffix='' if alternative is None else '_'+alternative
    groups=membership(table,'ABIDE_row_1based',360)
    if pairs:
        original_groups=groups.clone()
        for i,j in pairs:
            groups[i-1]=original_groups[j-1]
    assert torch.equal(groups.sum(0),membership(table,'ABIDE_row_1based',360).sum(0))
    feat_path=out/f'abide{suffix}.features.private.npz'
    if verify:
        with np.load(feat_path) as archive:
            assert str(archive['roster_hash'])==sig
            ordered,means=archive['ordered'],archive['means']
    else:
        seed_all(11)
        model=NetworkGPS(**oldcfg['model'])
        model.load_state_dict(ck['model'])
        model.eval().requires_grad_(False)
        ordered=np.empty((436,360,32),np.float32); means=np.empty((436,32),np.float32)
        upper=np.triu_indices(360,1)
        with np.load(run/'stage_probe_436/Glasser360.features.private.npz') as archive:
            assert str(archive['roster_hash'])==sig
            raw=archive['raw']
        with torch.inference_mode():
            banks={}
            for i,k in enumerate(ids):
                a=source_matrix(sources[k],360,banks)
                np.testing.assert_array_equal(raw[i],np.arctanh(np.clip(a[upper],-.999999,.999999)))
                t=torch.from_numpy(a)
                g=augmented_graph(t,torch.zeros_like(t,dtype=torch.bool),groups)
                h=model.encode(Batch.from_data_list([g]))
                ordered[i]=h.numpy()
                means[i]=h.mean(0).numpy()
        np.savez(feat_path,ordered=ordered,means=means,roster_hash=sig)
    predictions={'ordered_CABNP':fit(ordered.reshape(1,436,-1).astype(float),y,folds,cfg['C']),
                 'mean_CABNP':fit(means.astype(float)[None],y,folds,cfg['C'])}
    with np.load(run/'stage_probe_436/Glasser360.oof.private.npz') as z:
        predictions.update(raw=z['raw'],mean_original=z['node_mean'])
    predictions['ordered_original']=np.load(run/'ordered_nodes_436/Glasser360.oof.private.npy')
    metrics={k:fold_metrics(p,y,folds,cfg['threshold']) for k,p in predictions.items()}
    assert all(summarize(metrics[k].mean(axis=(0,1)))==original['scores'][name]['mean']
               for k,name in [('raw','raw'),('ordered_original','ordered'),('mean_original','node_mean')])
    score={k:{'mean':summarize(v.mean(axis=(0,1))),'by_fold':v[0].tolist()} for k,v in metrics.items()}
    diff={}
    for x,z in [('ordered_CABNP','ordered_original'),('mean_CABNP','mean_original'),('ordered_CABNP','raw')]:
        v=metrics[x]-metrics[z]
        diff[x+' minus '+z]={'mean':summarize(v.mean(axis=(0,1))),'by_fold':v[0].tolist(),
                             'AUROC_interval':paired_interval(y,folds,predictions[x],predictions[z],cfg)}
    a={k:v['mean']['AUROC'] for k,v in score.items()}
    record={'ABIDE_order':alternative or 'canonical','alternative_pairs_1based':pairs,'score':score,'differences':diff,'before_gap':a['raw']-a['ordered_original'],
            'after_gap':a['raw']-a['ordered_CABNP'],'closure_fraction':(a['ordered_CABNP']-a['ordered_original'])/(a['raw']-a['ordered_original']),
            'fold_subject_hash':sig,'config':cfg,'training_hash':fingerprint(out/'hcp/last.pt'),
            'prior_weight_hash':fingerprint(base/'last.pt'),'ABIDE_features_hash':fingerprint(feat_path),
            'memberships_hash':fingerprint(table),'hcp_validation_mask':ck['validation_mask_sha256'],
            'hcp_epoch':ck['epoch'],'hcp_steps':history['optimizer_steps'],
            'hcp_validation_MSE':[old_ck['history'][0]['validation']['mse'],history['validation']['mse']]}
    dest=out/f'result{suffix}.json'
    if verify:
        # Independent checkpoint replay on the original validation masks and all five HCP views.
        from fcfoundation.training import masks_for
        val=torch.load(root/'stage4_ofat_20261111/fc.private.pt',weights_only=False,mmap=True,map_location='cpu')['validation']
        masks=masks_for(val,oldcfg,'validation')
        seed_all(11)
        restored=NetworkGPS(**oldcfg['model'])
        restored.load_state_dict(ck['model'])
        restored.eval().requires_grad_(False)
        hcp_groups=membership(table,'HCP_row_1based',379)
        subject_errors=[]
        with torch.inference_mode():
            from fcfoundation.model import reconstruction_loss
            for subject,subject_masks in zip(val,masks):
                errors=[]
                for v,m in zip(subject['views'],subject_masks):
                    fc=v['fc']
                    graph=augmented_graph(fc,m,hcp_groups if v['atlas_id']=='GlasserFreesurfer' else None)
                    errors.append(float(reconstruction_loss(restored([graph])[0],fc,m)))
                subject_errors.append(np.mean(errors))
        np.testing.assert_allclose(np.mean(subject_errors),history['validation']['mse'],rtol=0,atol=1e-12)
        assert json.loads(dest.read_text())==record
        with np.load(out/f'abide{suffix}.oof.private.npz') as z:
            for k,v in predictions.items():np.testing.assert_array_equal(z[k],v)
    else:
        np.savez(out/f'abide{suffix}.oof.private.npz',**predictions)
        dest.write_text(json.dumps(record,indent=2,allow_nan=False))
    print('verified' if verify else 'fit')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--verify',action='store_true')
    p.add_argument('--alternative',choices=['all','short_all'])
    a=p.parse_args();run_probe(a.out.resolve(),a.verify,a.alternative)
