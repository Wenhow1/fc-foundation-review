"""Replay the two frozen comparators and retain paired errors for line A."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch
from hcp_mask_completion import pca, projections, read
from fcfoundation.network_features import NetworkGPS, augmented_graph, membership
from fcfoundation.training import data_digest, masks_for, atomic_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def replay(base, out):
    run = base / 'glasser_matched_epoch10_20261112'
    ctx = read(run/'hcp/context.json')
    cfg = ctx['config']
    cache = torch.load(base/'stage4_ofat_20261111/fc.private.pt', mmap=True, weights_only=False)
    train, val, second = (cache[k] for k in ('train','validation','second'))
    assert (len(train),len(val),len(second)) == (1668,72,72)
    assert all(a['subject_key']==b['subject_key'] for a,b in zip(val,second))
    assert all(data_digest(rows)==ctx[tag+'_data_sha256'] for rows,tag in [(train,'train'),(val,'validation')])
    masks = masks_for(val,cfg,'validation')
    mask_hash = hashlib.sha256(b''.join(m.numpy().tobytes() for row in masks for m in row)).hexdigest()
    assert mask_hash==read(run/'hcp/progress.json')['validation_mask_sha256']
    ckpt = run/'hcp/epoch_010.pt'
    prior = read(base/'hcp_reconstruction_20261114/results.json')
    assert sha(ckpt)==prior['checkpoint_sha256']['s11_e10']
    model = NetworkGPS(**cfg['model'])
    model.load_state_dict(torch.load(ckpt,weights_only=False)['model'])
    model.eval()
    groups = membership(run/'configs/glasser_cabnp/cortical_rows.tsv','HCP_row_1based',379)
    errors = {key:np.empty((72,5,2)) for key in ('mean','pca','s11_e10')}
    for j,v in enumerate(val[0]['views']):
        atlas = v['atlas_id']
        n = len(v['fc'])
        i,k = np.triu_indices(n,1)
        x = np.stack([view['fc'].numpy()[i,k] for row in train for view in row['views'] if view['atlas_id']==atlas]).astype(float)
        mean,basis = pca(x)
        del x
        for p,(a,b) in enumerate(zip(val,second)):
            av,bv = a['views'][j],b['views'][j]
            assert av['atlas_id']==bv['atlas_id']==atlas
            fc,mask = av['fc'],masks[p][j]
            visible = ~mask.numpy()[i,k]
            idx = i[~visible],k[~visible]
            g = augmented_graph(fc.masked_fill(mask,0),mask,groups if n==379 else None)
            if p==0:
                alternate = augmented_graph(fc.masked_fill(mask,-.25),mask,groups if n==379 else None)
                assert all(torch.equal(getattr(g,t),getattr(alternate,t)) for t in ('x','edge_index','edge_attr'))
                assert torch.equal(model([g])[0],model([alternate])[0])
            pred = {'mean':mean[~visible],'pca':next(projections(visible,fc.numpy()[i[visible],k[visible]],mean,basis,(64,))),
                    's11_e10':model([g])[0].numpy()[idx]}
            for name,values in pred.items():
                errors[name][p,j] = [np.mean((target['fc'].numpy()[idx].astype(float)-values)**2) for target in (av,bv)]
        for name,z in errors.items():
            np.testing.assert_allclose(z[:,j].mean(0),prior['atlases'][atlas]['metrics'][name]['mse'],rtol=0,atol=1e-7)
        print('verified',atlas,flush=True)
    overall = {key:(100*(1-z.mean((0,1))/errors['mean'].mean((0,1)))).tolist() for key,z in errors.items()}
    for key,expected in [('pca',[61.86,21.76]),('s11_e10',[55.58,-2.10])]:
        np.testing.assert_array_equal(np.round(overall[key],2),expected)
    np.savez(out/'anchors.private.npz',**errors)
    atomic_json(out/'anchor_receipt.json',{'rest1_rest2_percent':overall,'validation_mask_sha256':mask_hash,'checkpoint_sha256':sha(ckpt),'errors_sha256':sha(out/'anchors.private.npz')})
    print(overall,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    replay(*map(Path,sys.argv[1:]))
