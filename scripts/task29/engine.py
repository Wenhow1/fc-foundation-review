"""Task-22 numerical entry points, with only the visible-feature builder and prediction adapted."""
import hashlib
import json
import os
import random
import time
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import worker as w
import metrics22
import gps_stability_run as stable
from gps_capacity_run import V1 as V1_BASE
from model23 import Model,prepare
from configs import config,DATA
from geometry import read,sha

FC=Path('/root/autodl-tmp/fc')
OPS=FC/'ops/task29'
RUN=FC/'runs/task29'
HIST=FC/'runs/task22'
N=4113
B=('Yeo7_strict','Yeo17_strict','CAB12','Schaefer100')
TIAN=('TianS1','TianS2','TianS3','TianS4')
SCALES={'V0':(), 'V1':B,'V2':B+TIAN,'V3':B+('Schaefer200',),'V4':B+TIAN+('Schaefer200',),'K':B+('Knowledge50',),'KR':B+('Knowledge50',)}
WIDTHS=dict(zip(B+TIAN+('Schaefer200','Knowledge50'),(7,17,12,100,16,32,50,54,200,50)))
SIZES={116:'Schaefer116',246:'BN246',349:'Gordon349',379:'Glasser379',416:'Schaefer416'}
BANKS={k:OPS/'inputs'/n for k,n in [('base','base'),('fine','fine'),('extra','extra'),('knowledge','knowledge')]}
def dump(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);w.atomic_json(p,data)
def specification(arm,seed,shuffled=False):
    return dict(**{**config('C5'),'seed':seed},variant=arm,scales=list(SCALES[arm]),scale_sizes=[WIDTHS[s] for s in SCALES[arm]],
                shuffle_all=shuffled,shuffle_knowledge=(arm=='KR'),statistics_dim=5+3*sum(WIDTHS[s] for s in SCALES[arm])+len(SCALES[arm]),statistics_width=384,coordinate_width=128,weight_decay=.01,clip=1.,warmup_updates=1668,mask_fraction=.5)
def build_model(c):
    return (Model(c,'M1',c['scale_sizes']) if c['scales'] else w.make_model(c,'A2'))
@lru_cache(None)
def index(bank):return read(BANKS[bank]/'index.json')
@lru_cache(None)
def membership(cell,s,shuffle):
    source='base' if s in B[:3] else 'fine' if s=='Schaefer100' else 'knowledge' if s=='Knowledge50' else 'extra'
    entry=index(source)[cell];path=BANKS[source]/entry['file']
    assert sha(path)==entry['sha256']
    with np.load(path,allow_pickle=False) as z:
        mat=z[s]
        assert mat.shape[1]==WIDTHS[s] and np.isfinite(mat).all() and mat.min()>=0 and mat.max()<=1.000001
        if s!='Knowledge50':assert (mat.sum(1)<=1.000001).all()
        if shuffle:
            ident=path.stem
            if ident.startswith('sphere-'):ident=ident.rsplit('-',1)[0]
            elif source=='fine' and not ident.startswith(('HCP_','ABIDE_')):ident=cell
            salt=int.from_bytes(hashlib.sha256((ident+'|'+s).encode()).digest()[:4],'little')
            perm=np.random.default_rng(np.random.SeedSequence([11,salt])).permutation(len(mat))
            if s+'_perm' in z:
                if source!='knowledge':return torch.from_numpy(z[s+'_random'].copy()) if np.array_equal(z[s+'_random'],mat[z[s+'_perm']]) and np.array_equal(np.sort(z[s+'_perm']),np.arange(len(mat))) else invalid()
            mat=mat[perm]
        return torch.from_numpy(mat.copy())
def invalid():raise ValueError('invalid published row shuffle')
def graph(c,cell,fc,mk,xyz):
    matrices=[membership(cell,s,c['shuffle_all'] or (s=='Knowledge50' and c['shuffle_knowledge'])) for s in c['scales']]
    return prepare(fc,mk,xyz,matrices,'M1')

def update(m,opt,r,items,c,e,step):
    if not c['scales']:return w.update(m,opt,r,items,e,step,c['lr'])
    cells={id(fc):r['dataset']+'/'+a for a,fc,_ in items}
    with patch.object(w,'prepare_graph',lambda fc,mk,t,arm:graph(c,cells[id(fc)],fc,mk,t['true'])),patch.object(w,'predict',lambda _,g,ij:m(g,ij)):
        return w.update(m,opt,r,items,e,step,c['lr'])

def evaluate(m,c,e,d,cache,tables,rows,seen,internal):
    d.mkdir(exist_ok=True,parents=True);m.eval()
    underlying=m.encoder if c['scales'] else m
    # The task-22 evaluator saves paired arrays at 10/15/20; preserve all original epoch numbers.
    with ExitStack() as st:
        if c['scales']:
            st.enter_context(patch.object(stable,'prepare_graph',lambda fc,mk,t,arm:graph(c,'HCP-Aging/'+SIZES[len(fc)],fc,mk,t['true'])))
            st.enter_context(patch.object(stable,'predict',lambda _,g,ij:m(g,ij)))
        h=metrics22.hcp_eval(underlying,cache,tables,e,d)
    v=None
    if internal:
        current=[]
        def tagged(r,base,seen_set):
            for a,fc,xyz in w.views(r,base,seen_set):
                current[:]=[r['dataset']+'/'+a]; yield a,fc,xyz
        with ExitStack() as st:
            if c['scales']:
                st.enter_context(patch.object(metrics22,'views',tagged))
                st.enter_context(patch.object(metrics22,'prepare_graph',lambda fc,mk,t,arm:graph(c,current[0],fc,mk,t['true'])))
                st.enter_context(patch.object(metrics22,'predict',lambda _,g,ij:m(g,ij)))
            v=metrics22.internal_eval(underlying,rows,seen,d)
    return h,v
def data():
    assert sha(DATA/'receipt.json')=='b235353236478c2ca53512ed0270cd663998273ee772c5923945abdb12aaf7b4'
    parent=w.ensure();receipt=read(DATA/'receipt.json')
    for f,h in receipt['files'].items():assert sha(DATA/f)==h
    for f,k in [('v2_baselines.private.json','parent_validation_denominators'),('validation_masks.bin','parent_mask_file'),('validation_masks_index.json','parent_mask_index')]:assert sha(Path('private')/f)==receipt[k]
    rows=read(DATA/'index.private.json')
    assert len(rows)==len(parent)==4330 and all(all(r[k]==v for k,v in p.items()) for r,p in zip(rows,parent))
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    assert (len(train),len(val))==(4113,217)
    cache=w.dev_data()
    for key,h in [('validation','validation_data_sha256'),('second','validation_rest2_sha256')]:assert len(cache[key])==72 and w.data_digest(cache[key])==w.CONTEXT[h]
    return train,val,cache,w.coordinates(w.T10)
def configure():
    w.configure_gpu();torch.cuda.set_per_process_memory_fraction(.98)
def restore(p,m,opt,c):
    ck=torch.load(p,weights_only=False,map_location='cpu')
    assert ck['config']==c and ck['binding']==binding() and ck['step']==len(ck['history'])*N
    m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
    torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
    return ck['history'],ck['best'],ck['flags']
def binding():
    return [sha(OPS/'input_binding.json'),sha(OPS/'protocol.md')]
