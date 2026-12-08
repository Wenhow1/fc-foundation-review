"""CPU-only audit of final masked-edge MSEs. Emit aggregate scalar values only."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root, retest=False):
    data = root/'data'
    bank = data/'gps_baseline_v1_gpu_20261117'
    fn = bank/'hcp_errors.private.npy'
    assert sha(fn) == read(bank/'hcp_result.json')['errors_sha256']
    errors = np.load(fn, allow_pickle=False)
    assert errors.shape == (72,5,7,2)
    base, pca = errors[:,:,0,:].mean((0,1)), errors[:,:,1,:].mean((0,1))
    v21 = data/'task21_scale/v21'
    refs = read(data/'task18_preflight_673aac7/private/v2_baselines.private.json')
    refs.update(read(v21/'new_baselines.private.json'))
    groups = defaultdict(list)
    den, pc = [], []
    for row in read(v21/'index.private.json'):
        if row['split'] != 'validation':
            continue
        ds,pid = row['dataset'],row['id']
        for atlas in row['atlases'] + (['AAL116sphere'] if 'additional' in row else []):
            groups[ds,pid].append(len(den))
            d,p = refs['|'.join((ds,pid,atlas))]
            den.append(d)
            pc.append(np.nan if p is None else p)

    def average(arr,eligible=False):
        arr=np.asarray(arr)
        values=[]
        for ids in groups.values():
            ids=[i for i in ids if not eligible or np.isfinite(pc[i])]
            if ids:
                values.append(arr[ids].mean())
        return float(np.mean(values))

    assert len(groups)==217 and len(den)==672
    values={}
    for arm in ('V4','random','V0'):
        for seed in (11,12,13):
            name=f'{arm}_{seed}'
            folder=root/'runs'/('task32/S2' if name=='V4_11' else 'task33/'+name)/'e20'
            h,v=folder/'e20.private.npy',folder/'internal.private.npy'
            if not (h.exists() and v.exists()):
                continue
            h=np.load(h);v=np.load(v)
            assert h.shape==(72,5,2) and v.shape==(672,) and np.isfinite(h).all() and np.isfinite(v).all()
            values[name]=[*h.mean((0,1)),average(v),average(v,True)]
    out=dict(order=['REST1','REST2','v21_all','v21_PCA_eligible'],models=values,
             baseline=[*base,average(den),average(den,True)],
             pca=[*pca,None,average(pc,True)],
             pca_people=sum(any(np.isfinite(pc[i]) for i in g) for g in groups.values()),
             pca_views=int(np.isfinite(pc).sum()))
    if retest:
        import torch
        from fcfoundation.training import data_digest,seed_for
        from fcfoundation.model import edge_mask
        torch.set_num_threads(1)
        freeze=read(data/'coordinate_b_20261117/freeze.json')
        folder=data/'stage4_ofat_20261111'
        cache=torch.load(folder/'fc.private.pt',map_location='cpu',mmap=True,weights_only=False)
        r1,r2=cache['validation'],cache['second']
        assert len(r1)==len(r2)==72 and len({tuple(a['subject_key']) for a in r1})==72
        for records,k in ((r1,'validation_data_sha256'),(r2,'validation_rest2_sha256')):
            assert data_digest(records)==freeze[k]
        packed=(folder/'hcp72_masks.bin').read_bytes()
        offset=0;mask_hash=hashlib.sha256();sub=[]
        for a,b in zip(r1,r2):
            assert a['subject_key']==b['subject_key'] and len(a['views'])==len(b['views'])==5
            per=[]
            for v,z in zip(a['views'],b['views']):
                assert v['atlas_id']==z['atlas_id']
                x,y=v['fc'],z['fc']
                mask=edge_mask(x,.5,seed_for(11,a['subject_key'],v['atlas_id'],'validation',0))
                mb=mask.numpy();mask_hash.update(mb.tobytes())
                bits=np.packbits(mb.ravel(),bitorder='little').tobytes()
                assert bits==packed[offset:offset+len(bits)]
                offset+=len(bits)
                upper=mask.triu(1)
                per.append(float((x[upper].double()-y[upper].double()).square().mean()))
            sub.append(np.mean(per))
        assert offset==len(packed) and mask_hash.hexdigest()==freeze['validation_mask_sha256']
        mse=float(np.mean(sub))
        out['retest']=dict(mse=mse,E_pct=100*(1-mse/base[1]),mask_sha256=mask_hash.hexdigest())
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--retest',action='store_true')
    args=parser.parse_args()
    print(json.dumps(audit(args.root,args.retest),allow_nan=False,indent=2))
