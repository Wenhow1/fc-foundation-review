"""CPU-only replay of validation edges and signed REST2 scan pairs."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

import numpy as np

from frozen_checkpoint import T, bind, torch
from v2_release import GEOMETRY
from v2_train import Clean
import design_rest2_72 as reference
from external16.protocol import digest, read, write
from task22.registry import G, MODEL, OUT

MASK_MODELS = ('NM0-C3ns-half',MODEL,'NM30-C3ns-half')
REST_STAGES = (('unmasked',None),('masked',11),('masked',12),('masked',13),
               ('masked',14),('masked',15),('scale-0.8',None))


@lru_cache(None)
def rest_inputs():
    a,b,coords,den,_,_ = reference.inputs_and_reference(
        archive_root=T.parents[1]/'data',roster_root=T.parent/'task6/split-design')
    return a,b,coords,den[:,:,1].mean(1)


def stable_seed(s,person,atlas):
    return int.from_bytes(hashlib.sha256(repr((s,person,atlas)).encode()).digest()[:8],'little')


def graph(build, cell, fc, coords, mask, mode, seed_value, person):
    generator = (torch.Generator().manual_seed(stable_seed(seed_value,person,cell))
                 if mode=='masked' else None)
    atlas,profile,g = build(cell,fc,coords,mask,generator,mode=='masked')
    if mode=='scale-0.8':
        # Scaling approximates the mean of the two train-masked branches.
        diagonal = profile.diag().clone()
        profile.mul_(.8)
        profile.diagonal().copy_(diagonal)
        g.x[:,3:491].mul_(.8)
    return atlas,profile,g


def predict(model, view, pairs):
    z = model.encode([view])[0]
    parts = []
    for block in pairs.split(2048,1):
        u,v = z[block[0]],z[block[1]]
        parts.append(model.decoder(torch.cat((u+v,(u-v).abs(),u*v),1)).flatten())
    return torch.cat(parts).double()


@torch.inference_mode()
def rest_errors(model, build, mode='unmasked', seed_value=None, transform=None):
    from gps_baseline_v1 import make_mask
    from hcp_coordinate_holdout import FAMILIES
    a,b,coords,den = rest_inputs()
    errors = []
    for first,second in zip(a,b,strict=True):
        view_errors = []
        for left,right in zip(first['views'],second['views'],strict=True):
            fc = left['fc'] if transform is None else transform(left['fc'])
            target = right['fc'] if transform is None else transform(right['fc'])
            mask = make_mask(first,left,'validation',0)
            pairs = mask.triu(1).nonzero().T
            atlas = FAMILIES[len(fc)]
            g = graph(build,'HCP-Aging/'+atlas,fc,coords[first['subject_key'][0],len(fc)]['true'],
                      mask,mode,seed_value,first['subject_key'])
            view_errors.append(float((predict(model,g,pairs)-target[tuple(pairs)]).square().mean()))
        errors.append(np.mean(view_errors))
    return np.asarray(errors),den


@torch.inference_mode()
def validation_errors(model, build, mode, seed_value, transform=None):
    data = Clean()
    data.use_double_holdout('Clean',design=True)
    assert len(data.validation)==191
    errors = []
    for person in data.validation:
        view_errors = []
        for atlas,fc,coords in data.views(person):
            if transform is not None:
                fc = transform(fc)
            mask = torch.from_numpy(data.masks[person,atlas])
            pairs = mask.triu(1).nonzero().T
            cell = person.split('/')[0]+'/'+atlas
            g = graph(build,GEOMETRY.get(cell,cell),fc,coords,mask,mode,seed_value,person)
            view_errors.append(float((predict(model,g,pairs)-fc[tuple(pairs)]).square().mean()))
        errors.append(np.mean(view_errors))
    return np.asarray(errors)


def baseline(tag):
    if tag in G:
        path = Q/'eval'/tag/'reconstruction.json'
        return read(path) if path.is_file() else None
    model,build,ck,path,_ = bind(tag)
    sha = digest(path)
    runs = []
    for mode,seed_value in REST_STAGES:
        name = f'{mode}-{seed_value}' if seed_value else mode
        partial = D/'private'/f'{tag}-{name}.json'
        if partial.is_file():
            r = read(partial)
            assert r['sha']==sha
        else:
            write(OUT/'mask-progress.json',dict(model=tag,mode=mode,seed=seed_value))
            rest,den = rest_errors(model,build,mode,seed_value)
            vals = None if mode=='scale-0.8' else validation_errors(model,build,mode,seed_value).tolist()
            r = dict(sha=sha,rest=rest.tolist(),den=den.tolist(),mse=vals)
            write(partial,r)
        runs.append(dict(mode=mode,seed=seed_value,rest=float(100*(1-np.mean(r['rest'])/np.mean(r['den']))),
                         mse=None if r['mse'] is None else float(np.mean(r['mse']))))
    out = []
    for mode in ('unmasked','masked','scale-0.8'):
        matched = [r for r in runs if r['mode']==mode]
        out.append(dict(tag=tag,mode=mode,rest=float(np.mean([r['rest'] for r in matched])),
                        mse=None if matched[0]['mse'] is None else float(np.mean([r['mse'] for r in matched])),
                        seeds=[r['seed'] for r in matched],n=191,rest_n=72,checkpoint=sha))
    return out


if __name__=='__main__':
    os.umask(0o077)
    rows = []
    for tag in MASK_MODELS:
        rows.extend(baseline(tag))
        write(OUT/'node-mask.json',rows)
    write(OUT/'mask-progress.json',dict(state='complete'))
