"""Compare native Power with and without audited network membership, with a fixed Glasser head."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit,logit
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Batch
from run_abide_encoded_pair import (NetworkGPS,augmented_graph,cohort,csv_rows,model_hash,one_fold,outcome,
                                    paired_interval,read,seed_all,sha,source_matrix)
from run_abide_raw_pair import combine


def run(out,verify):
    cfg=read(out/'protocol.json')
    rows,roster,prior=cohort(out)
    y=np.array([r['y'] for r in rows]);fold=np.array([r['fold'] for r in rows])
    raw=out.parent/'abide_raw_glasser_power_436_20261112'
    previous=out.parent/'abide_encoded_pair_436_20261112'
    trajectory=out.parent/'glasser_matched_epoch10_20261112'
    protocol=read(raw/'protocol.json')
    assert sha(raw/'protocol.json')==cfg['raw_protocol_sha256'] and roster==cfg['roster_sha256']
    assert sha(Path(one_fold.__code__.co_filename))==cfg['raw_fit_script_sha256']
    cp=trajectory/'hcp/epoch_010.pt'
    assert sha(cp)==cfg['checkpoint_sha256']
    seed_all(11)
    model=NetworkGPS(**read(trajectory/'hcp/context.json')['config']['model'])
    model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'])
    model.eval().requires_grad_(False)
    audit=read(out/'audit.json')
    assert sha(out/'mapping.tsv')==audit['mapping_sha256']
    groups=torch.zeros(264,12)
    with (out/'mapping.tsv').open() as f:
        for i,r in enumerate(csv.DictReader(f,delimiter='\t')):
            assert int(r['row'])==i+1
            if int(r['network']):groups[i,int(r['network'])-1]=1
    assert groups.sum().item()==audit['decision_counts']['accepted']
    source_index=out.parent/'abide_person_inventory_20261111/usable_views.private.csv'
    assert sha(source_index)==read(prior/'freeze.json')['view_index']
    sources={r['SUB_ID']:r for r in csv_rows(source_index) if r['atlas']=='Power264'}
    with np.load(previous/'predictions.private.npz') as saved:
        assert str(saved['roster_hash'])==roster
        np.testing.assert_array_equal(saved['fold'],fold);np.testing.assert_array_equal(saved['y'],y)
        probs={'Glasser':saved['Glasser']}
        old_power=saved['Power'];old_pair=saved['Glasser_plus_Power']
    mask=torch.zeros(264,264,dtype=torch.bool)
    settings={}
    for label,assignment in [('off',None),('on',groups)]:
        x=np.empty((len(y),264*32),np.float32);banks={}
        with torch.inference_mode():
            for i,r in enumerate(rows):
                fc=torch.from_numpy(source_matrix(sources[r['id']],264,banks))
                graph=augmented_graph(fc,mask,assignment)
                x[i]=model.encode(Batch.from_data_list([graph])).numpy().reshape(-1)
        z=np.empty(len(y));settings[label]=[]
        for k in range(5):
            tr,te=np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
            inner=list(StratifiedKFold(5,shuffle=True,random_state=20261112+k).split(tr,y[tr]))
            calibrated,_,info=one_fold(x,y[tr],tr,te,inner,protocol['C_grid'])
            z[te]=calibrated;settings[label].append(info['C'])
        probs['Power_'+label]=expit(z)
        probs['pair_'+label]=expit(combine(logit(probs['Glasser']),z))
        print('fit',label,flush=True)
    assert model_hash(model)==cfg['model_state_sha256']
    np.testing.assert_array_equal(probs['Power_off'],old_power)
    np.testing.assert_allclose(probs['pair_off'],old_pair,rtol=0,atol=2e-15)
    metrics={name:outcome(p,y,fold) for name,p in probs.items()}
    contrasts={}
    for a,b in [('Power_on','Power_off'),('pair_on','pair_off'),('pair_on','Glasser'),('pair_off','Glasser')]:
        contrasts[a+' minus '+b]={'AUROC_difference':metrics[a]['AUROC']-metrics[b]['AUROC'],
            'interval':paired_interval(y,fold,probs[a][None],probs[b][None],protocol)}
    result={'metrics':metrics,'contrasts':contrasts,'selected_C':settings,'roster_sha256':roster,
            'protocol_sha256':sha(out/'protocol.json'),'mapping_sha256':audit['mapping_sha256'],'script_sha256':sha(Path(__file__))}
    if verify:
        assert result==read(out/'results.json')
        with np.load(out/'scores.private.npz') as saved:
            for k,p in probs.items():np.testing.assert_array_equal(p,saved[k])
        (out/'verification.json').write_text(json.dumps({'fresh_replay':True,'result_sha256':sha(out/'results.json')})+'\n')
    else:
        (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        np.savez(out/'scores.private.npz',**probs)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--verify',action='store_true')
    args=p.parse_args();run(args.out.resolve(),args.verify)
