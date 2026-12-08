"""Check a verified FC-only export and discard a 50-update training smoke test."""
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from abide_stage_probes import source_matrix
from corpus_v2_reader import PersonDataset
from fcfoundation.paths import data_root, verify_probe_index
from fcfoundation.training import data_digest
from gps_baseline_v1_probe import ARCH, ATLASES, cohort, csv_rows
from gps_capacity_run import coordinates, make_model, process_mib
from gps_stability_run import cfg, evaluate
from v2_pretrain_preflight import CONTEXT, T10, configure_gpu, dev_data, digest_model, ensure, init, make_mask, read, root, sha, step
from v2_production_baselines import masks
from v2_production_worker import load

def check_views(rows):
    ds = PersonDataset(root, split="all")
    cells = defaultdict(list)
    for i,r in enumerate(rows):
        assert ds.index[i] == r
        for a in r["atlases"]:
            cells[(r["dataset"],a)].append(i)
    checked = {}
    for (name,a), candidates in sorted(cells.items()):
        train=[i for i in candidates if rows[i]["split"]=="train"]
        val=[i for i in candidates if rows[i]["split"]=="validation"]
        chosen=[train[j] for j in np.linspace(0,len(train)-1,4,dtype=int)]+[val[0]]
        assert len(set(chosen))==5
        expected=np.loadtxt(root/"txt"/f"{name}__{a}.txt")
        for i in chosen:
            assert sha(root/rows[i]["cache"])==rows[i]["sha256"]
            (fc,xyz,valid), = [(x,y,z) for tag,x,y,z in ds[i] if tag==a]
            assert fc.shape==(len(xyz),len(xyz)) and valid.all()
            assert np.isfinite(fc).all() and abs(fc).max()<=1.00001
            np.testing.assert_allclose(fc,fc.T,atol=1e-5,rtol=0)
            np.testing.assert_allclose(np.diag(fc),1.,atol=1e-6)
            np.testing.assert_allclose(100*xyz,expected,atol=.0051,rtol=0)
        checked[name+"/"+a]=len(chosen)
    assert len(checked)==25
    return checked

def mask_checks(rows, cache):
    import hashlib
    m=masks()
    h=hashlib.sha256()
    for r in rows:
        if r['split']=='validation':
            for a in r['atlases']:
                h.update(m[r['dataset'],r['id'],a].tobytes())
    assert len(m)==661 and h.hexdigest()==read(Path('cpu_receipt.json'))['v2_mask_sha256']
    raw=(data_root()/'stage4_ofat_20261111'/'hcp72_masks.bin').read_bytes()
    pos=0; v=hashlib.sha256()
    for p in cache['validation']:
        for x in p['views']:
            mk=make_mask(p,x,'validation',0).numpy();size=(mk.size+7)//8
            assert raw[pos:pos+size]==np.packbits(mk.ravel(),bitorder="little").tobytes()
            v.update(mk.tobytes());pos+=size
    assert pos==len(raw) and v.hexdigest()==CONTEXT['validation_mask_sha256']
    return dict(v2=h.hexdigest(),hcp72=v.hexdigest())

def probe_inputs():
    people,roster,prior=cohort(ARCH)
    assert roster==read(ARCH/'result.json')['roster_sha256']
    index=data_root()/'abide_person_inventory_20261111/usable_views.private.csv'
    verify_probe_index(index,prior,'view_index',read(prior/'freeze.json')['view_index'])
    src={(r['SUB_ID'],r['atlas']):r for r in csv_rows(index)}
    assert len(src)==436*4
    for a,n in ATLASES.items():
        bank={};upper=np.triu_indices(n,1)
        with np.load(prior/'stage_probe_436'/(a+'.features.private.npz')) as z:
            assert str(z['roster_hash'])==roster
            raw=z['raw']
        for i,p in enumerate(people):
            fc=source_matrix(src[p['id'],a],n,bank)
            np.testing.assert_array_equal(np.arctanh(np.clip(fc[upper],-.999999,.999999)),raw[i])
    return len(src)

def hcp_scores(cache, dest):
    assert set(cache)=={'validation','second','split_sha256'} and cache['split_sha256']==CONTEXT['cache_split_sha256']
    for k,field in [('validation','validation_data_sha256'),('second','validation_rest2_sha256')]:
        assert len(cache[k])==72 and data_digest(cache[k])==CONTEXT[field]
    tables=coordinates(T10);out={}
    for seed in (11,12,13):
        r=T10/'jobs'/f'S2_{seed}'
        ckpath=r/'epoch_010.pt'
        ck=torch.load(ckpath,weights_only=False,map_location='cpu')
        assert ck['config']==cfg('S2',seed) and len(ck['history'])==10
        m=make_model(ck['config'],'A2').cuda()
        m.load_state_dict(ck['model'])
        result=evaluate(m,cache,tables,10,dest)
        actual=np.load(dest/'e10.private.npy');ref=np.load(r/'e10.private.npy')
        assert actual.shape==ref.shape==(72,5,2)
        np.testing.assert_allclose(actual[:,:,1],ref[:,:,1],rtol=1e-5,atol=1e-6)
        den=np.load(data_root()/'gps_baseline_v1_gpu_20261117/hcp_errors.private.npy')[:,:,0,1]
        atlas_delta=100*(ref[:,:,1]-actual[:,:,1]).mean(0)/den.mean(0)
        delta=result['E'][1]-read(r/'epochs.json')[9]['E'][1]
        assert abs(delta)<=.01 and abs(atlas_delta).max()<=.01
        out[seed]=dict(school=read(r/'epochs.json')[9]['E'][1],target=result['E'][1],delta_pp=delta,
                       max_atlas_abs_pp=float(abs(atlas_delta).max()),max_person_atlas_abs_MSE=float(abs(ref[:,:,1]-actual[:,:,1]).max()),checkpoint_sha256=sha(ckpath))
    return out

def exclusive():
    txt=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return not any(line.strip().isdigit() and int(line)!=os.getpid() for line in txt.splitlines())

def short_run(rows):
    train=[r for r in rows if r['split']=='train']
    order=torch.randperm(len(train),generator=torch.Generator().manual_seed(12)).tolist()[:50]
    m,opt=init(11,'cuda')
    assert digest_model(m)==read(Path('cpu_receipt.json'))['initial_state_sha256']['11']
    # Same seed, first epoch order, all views, warmup, optimizer and clipping as task 18.
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    assert exclusive()
    seen=set();views=0;losses=[];peak=0;start=time.perf_counter()
    for t,i in enumerate(order,1):
        person=train[i];pairs=list(load(person,seen))
        vals,norm=step(m,opt,person,pairs,'cuda',t);views+=len(pairs)
        losses.extend(vals.values());assert np.isfinite(norm)
        if t%10==0:peak=max(peak,process_mib());assert exclusive()
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    assert len(losses)==views and np.isfinite(losses).all() and len(seen)==50
    return dict(steps=50,seed=11,views=views,min_view_loss=min(losses),max_view_loss=max(losses),seconds=elapsed,seconds_per_person=elapsed/50,
                minutes_scaled_4113=elapsed/50*4113/60,process_sample_MiB=peak,
                allocated_peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                reserved_peak_MiB=torch.cuda.max_memory_reserved()/2**20)

def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    configure_gpu()
    rows=ensure();cache=dev_data()
    report=dict(views=check_views(rows),masks=mask_checks(rows,cache),probe_views=probe_inputs(),
                hcp72=hcp_scores(cache,dest))
    report['smoke']=short_run(rows)
    (dest/'acceptance.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
