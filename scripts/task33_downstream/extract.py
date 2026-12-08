"""Extract deterministic frozen representations on the verified task 40 people."""
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import engine
from cohorts import digest
from common import FC, PRIVATE, PUBLIC, read, dump
from inputs import cohort, SelfPairReadout, prepare_graph, Batch
from stable_gps import configure_encoder

BASE = FC / 'runs/task33_downstream'
FIX = FC / 'runs/task30_adhd_single'
SIZES = dict(asd=917, adhd=543, sz_cobre=127, sz_ucla=171, sz_pooled=298)


def checkpoint(arm):
    local = BASE / 'ckpt' / (arm + '.pt')
    if local.is_file():
        return local
    folder = 'task32/S2' if arm == 'V4_11' else 'task33/' + arm
    return FC / 'runs' / folder / 'epoch_020.pt'


@torch.inference_mode()
def extract(arm, task, smoke):
    torch.set_num_threads(1)
    path = checkpoint(arm)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    family, seed = arm.split('_')
    cfg = ck['config']
    assert cfg['variant'] == ('V0' if family == 'V0' else 'V4') and cfg['seed'] == int(seed)
    assert cfg['shuffle_all'] == (family == 'random') and cfg['qk_norm'] and cfg['cosine']
    assert cfg['width'] == 512 and ck['step'] == 82260 and len(ck['history']) == 20
    hist = ck['history'][-1]
    with (BASE/'code/epochs.tsv').open() as f:
        row, = [r for r in csv.DictReader(f, delimiter='\t') if r['run']==arm and r['epoch']=='20']
    np.testing.assert_allclose([*hist['hcp']['E'], hist['v21']['all']['E']],
                               [float(row[k]) for k in ('REST1','REST2','v2.1_217')], atol=1e-8, rtol=0)
    extract_checked(arm,task,smoke,path,cfg,ck,BASE)


@torch.inference_mode()
def extract_checked(arm,task,smoke,path,cfg,ck,base):
    width=cfg['width']
    model = engine.build_model(cfg)
    encoder = model.encoder if cfg['scales'] else model
    configure_encoder(encoder, qk_norm=True)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()
    encoder.decoder = SelfPairReadout()
    spec, rows, folds, views = cohort(FC/'data/coordinate_v2_task17/revision-6ibr87eg', PRIVATE, PUBLIC, task)
    assert len(rows) == SIZES[task] and len(folds) == 5
    replacements = {}
    if task == 'adhd':
        index = FIX/'private/index.json'
        assert digest(index) == read(FIX/'source.json')['index_sha256']
        replacements = read(index)
        assert len(replacements)==114 and set(replacements)<=set(r['key'] for r in rows)
    folder = base/'private'/arm/task
    folder.mkdir(parents=True, exist_ok=True)
    binding = {'sha256':digest(path), 'roster':spec['roster_sha256'], 'n':len(rows)}
    target = folder/'features.npy'
    marker = folder/'features.json'
    if not smoke and target.exists():
        assert read(marker) == binding
        return
    if smoke:
        indices = [next((i for i,r in enumerate(rows) if r['key'] in replacements),0)]
    else:
        indices = range(len(rows))
        arr = np.lib.format.open_memmap(folder/'partial.npy', mode='w+', dtype='float32',
                                        shape=(len(rows), len(views[0][0])*width))
    for i in indices:
        fc, xyz, cell = views[i]
        rec = replacements.get(rows[i]['key'])
        if rec:
            p = FIX/'private'/rec['file']
            assert digest(p)==rec['sha256']
            fc = torch.from_numpy(np.load(p, allow_pickle=False))
        mask = torch.zeros_like(fc,dtype=torch.bool)
        if cfg['scales']:
            graph=engine.graph(cfg,cell,fc,mask,xyz)
            emb=model(graph,torch.arange(len(fc)).expand(2,-1)).reshape(len(fc),width)
        else:
            graph=prepare_graph(fc,mask,{'true':xyz},'A2')
            emb=encoder.encode(Batch.from_data_list([graph]))
        assert tuple(emb.shape)==(len(fc),width) and torch.isfinite(emb).all()
        if not smoke:
            arr[i]=emb.numpy().reshape(-1)
    if not smoke:
        arr.flush()
        del arr
        dump(marker,binding)
        os.replace(folder/'partial.npy',target)
    print(arm,task,'smoke' if smoke else 'extracted',flush=True)


if __name__=='__main__':
    extract(sys.argv[1],sys.argv[2],len(sys.argv)>3)
