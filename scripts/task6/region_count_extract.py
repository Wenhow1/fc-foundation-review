"""Replay original complete-FC regional inference, mapping each native H to two new targets."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parent
OPS=ROOT/'ops'
OLD=ROOT.parent/'task6-dev20-full'
ARCH=ROOT.parent/'arch25'
MAPS={45:ARCH/'slots116/full45',116:ARCH/'task5/a0/whole-AAL116-1',228:ARCH/'task5/228'}
INDEX={45:'b792c57e2426d64f7dc7f9fcf67cdeeb0a984607b90507e8ed75fdb5aaa5b188',
       228:'8543f484c2e58e7e6de491a5d4880d171ff9a6618719156cd054e3a555559d71'}
WEIGHTS={45:'7bf123942d4ed1bdde135ae32f70da89e53b745cb41393d3d2dfc5088e3267ff',
         116:'e5f0918c74b04df1cb12d3159a2c73a95d62e386a46c94a94c38e0a9893c86f0',
         228:'da7668204e4f4faf4601ef1f28842ac5d323a66882376a61552c97fa604f8a45'}
MANIFEST='39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66'
ENTRY='f110eb960a5d29889fb820a3aeb9283025dce1f916cbfb4fa9e060d54b301cc6'
TARGETS=(45,228)
TASKS=('ucla','adhd','asd')
sys.path.insert(0,str(OLD/'code'))
import dev20_features as f


def maps():
    import numpy as np
    import torch
    all_cells=None
    weights={};coverage={}
    for k,folder in MAPS.items():
        paths=sorted(folder.glob('*.npy'))
        by_file={p.name:f.digest(p) for p in paths}
        assert len(paths)==26 and hashlib.sha256(json.dumps(by_file,sort_keys=True,separators=(',',':')).encode()).hexdigest()==WEIGHTS[k]
        cells=set(by_file)
        assert all_cells is None or cells==all_cells
        all_cells=cells
        if k in INDEX:
            f.require_digest(folder/'index.json',INDEX[k])
            registry=f.read(folder/'index.json')
            assert len(registry)==26
            assert all(by_file[v['file']]==v['sha256'] for v in registry.values())
        for path in paths:
            cell=path.stem
            raw=np.load(path,allow_pickle=False)
            assert raw.ndim==2 and raw.shape[1]==k and np.isfinite(raw).all() and (raw>=0).all()
            den=raw.sum(0); support=den>0
            table=(raw/np.where(support,den,1)).T.astype('float32')
            assert np.allclose(table.sum(1),support.astype('float32'),atol=1e-5)
            weights[k,cell]=(torch.from_numpy(table),support)
            coverage[f'{k}/{cell}']=dict(nodes=raw.shape[0],slots=k,valid_target_slots=int(support.sum()),
                zero_source_nodes=int((raw.sum(1)==0).sum()),sha256=by_file[path.name])
    return weights,coverage


def signed_bank(k, manifest_rows, weights):
    import numpy as np
    h=hashlib.sha256()
    cells=set();paths=[]
    zero_views=zero_people=0; union_counts=[]
    for row in manifest_rows:
        ds=row['key'].split('/')[0]; person_union=np.zeros(k,dtype=bool)
        for atlas in row['atlases']:
            cell=ds+'__'+atlas
            _,support=weights[k,cell]
            person_union|=support
            zero_views+=int(not support.any())
            if cell not in cells:
                h.update(json.dumps([cell,support.astype(int).tolist()],separators=(',',':'),ensure_ascii=False).encode())
                cells.add(cell)
            paths.append((ROOT/str(k)/'features'/(hashlib.sha256(row['key'].encode()).hexdigest()+'__'+atlas+'.npy'),support))
        zero_people+=int(not person_union.any());union_counts.append(int(person_union.sum()))
    for path,support in paths:
        x=np.load(path,allow_pickle=False)
        assert x.shape==(k,1024) and x.dtype==np.float32 and np.isfinite(x).all() and not x[~support].any()
        h.update(hashlib.sha256(x.tobytes()).hexdigest().encode())
    return h.hexdigest(),dict(all_slots_empty_views=zero_views,all_slots_empty_people=zero_people,
        minimum_covered_slots_per_person=min(union_counts),maximum_covered_slots_per_person=max(union_counts))


def process(task,rows,reg,weights,model,mode):
    import numpy as np
    import torch
    from v2_model import inputs,legacy
    binding=f.read(OLD/'feature-status'/(task+'-binding.json'))
    assert binding['entry_sha256']==ENTRY and binding['checkpoint_sha256']==f.E20_SHA and binding['threads']==2
    assert binding['torch_version']==torch.__version__
    seen=set();new=views=0;t=time.monotonic()
    for i,row in enumerate(rows):
        atlaslist=row['atlases']
        flag=ROOT/'private'/task/(hashlib.sha256((row['dataset']+'/'+row['id']).encode()).hexdigest()+'.json')
        if flag.is_file():
            saved=f.read(flag)
            assert saved['views']==len(atlaslist) and all(f.feature_path(ROOT/str(k),row,a).exists() for k in TARGETS for a in atlaslist)
            views+=len(atlaslist); continue
        out=legacy.e.w.views(row,legacy.e.DATA,seen)
        matched=[]
        for atlas,fc,xyz in out:
            assert atlas in atlaslist and atlas not in matched
            cell=row['dataset']+'__'+atlas;n=len(fc)
            assert fc.shape==(n,n) and xyz.shape==(n,3) and torch.isfinite(xyz).all() and torch.isfinite(fc).all()
            assert fc.abs().max()<=1.00001 and torch.allclose(fc,fc.T,atol=1.e-5,rtol=0)
            graph=inputs(cell.replace('__','/',1),fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)
            assert graph[2].edge_index.shape==(2,n*(n-1))
            hidden=model.encode([graph])
            assert len(hidden)==1 and hidden[0].shape==(n,1024)
            check,valid=model.pooled([graph],hidden,[row['dataset']])
            ref=np.load(f.feature_path(OLD,row,atlas),allow_pickle=False)
            if not np.array_equal(check[0].numpy(),ref):
                raise ValueError(f'AAL116 replay differs for {cell}: max abs {np.max(np.abs(check[0].numpy()-ref))}')
            assert np.array_equal(valid[0].numpy(),np.load(OLD/'coverage'/(cell+'.npy'),allow_pickle=False))
            for k in TARGETS:
                w,m=weights[k,cell]
                assert w.shape==(k,n)
                x=(w@hidden[0]).numpy()
                assert x.shape==(k,1024) and x.dtype==np.float32 and np.isfinite(x).all() and not x[~m].any()
                path=f.feature_path(ROOT/str(k),row,atlas)
                f.atomic_write(path,lambda fp: np.save(fp,x,allow_pickle=False))
            matched.append(atlas);views+=1;new+=1
        assert sorted(matched)==sorted(atlaslist)
        f.write_json(flag,dict(views=len(matched),aal116_elementwise_equal=True))
        if (i+1)%25==0 or i==0:
            f.write_json(OPS/(task+'-progress.json'),dict(people_complete=i+1,views=views,views_this_run=new,
                         seconds=time.monotonic()-t,mode=mode))
    if mode=='pilot':
        return dict(people=len(rows),views_checked=views,aal116_elementwise_equal=True,seconds=time.monotonic()-t)
    bank={}; coverage={}
    for k in TARGETS:
        bank[str(k)],coverage[str(k)]=signed_bank(k,reg,weights)
    receipt=dict(task=task,people=len(rows),views=views,aal116_elementwise_equal_views=views,
                 first_to_last_seconds=time.monotonic()-t,bank_sha256=bank,coverage=coverage,
                 checkpoint_sha256=f.E20_SHA,manifest_sha256=MANIFEST,maps_fingerprint=WEIGHTS)
    f.write_json(OPS/(task+'-features-done.json'),receipt)
    return receipt


def execute(mode):
    for k in TARGETS:
        for kind in ('features','coverage'):
            (ROOT/str(k)/kind).mkdir(parents=True,exist_ok=True)
    for task in TASKS:
        (ROOT/'private'/task).mkdir(parents=True,exist_ok=True)
    f.require_digest(Path(f.__file__),ENTRY)
    f.require_digest(OLD/'manifest.json',MANIFEST)
    f.cpu_runtime()
    import torch
    assert not torch.cuda.is_available() and torch.get_num_threads()==2
    all_rows=f.read(OLD/'manifest.json')['tasks']
    w,coverage=maps()
    signature=dict(checkpoint_sha256=f.E20_SHA,manifest_sha256=MANIFEST,maps_fingerprint=WEIGHTS,
                   original_extractor_sha256=ENTRY,extractor_sha256=f.digest(Path(__file__)),torch_version=torch.__version__)
    bound=OPS/'binding.json'
    if bound.exists():assert f.read(bound)==json.loads(json.dumps(signature))
    else: f.write_json(bound,signature)
    f.write_json(OPS/'geometry.json',coverage)
    model,cfg=f.checkpoint()
    assert model.training is False and cfg['cohort']=='design-clean'
    results={};total_views=0
    rows_by_task={}
    for task in TASKS:
        rows,requested=f.approved_rows(OLD,task)
        rows_by_task[task]=rows
        for cell,expected in requested.items():
            assert coverage['116/'+cell]['sha256']==expected
            for k in TARGETS:
                mask=w[k,cell][1]
                f.atomic_write(ROOT/str(k)/'coverage'/(cell+'.npy'),lambda fp: __import__('numpy').save(fp,mask,allow_pickle=False))
        total_views+=sum(len(v['atlases']) for v in rows)
    free=shutil.disk_usage(ROOT).free; prospective=total_views*4*1024*sum(TARGETS)
    # Shared volume also holds the active 2L, 4L and mask50 training trajectories.
    old_ref=ROOT.parent/'task6/train/design-region-v1/design-clean'
    pending=0
    for arm,root,ref in [('full','task6-depth-lr1203','full'),('full-4L','task6-depth-lr1203','full-4L'),
                         ('profile-mask-50','task6-profile-mask50-1203','full')]:
        directory=ROOT.parent/root/'train/design-region-v1/design-clean'/(arm+'-b16-w0.1')
        history=directory/'metrics.json'
        left=20-(len(f.read(history)) if history.is_file() else 0)
        pending+=(left+2)*(old_ref/(ref+'-b16-w0.1')/'epoch_020.pt').stat().st_size
    assert free>prospective+pending+12*2**30
    f.write_json(OPS/'resource.json',dict(views=total_views,cache_bytes_planned=prospective,free_disk_bytes=free,
        reserved_training_checkpoint_bytes=pending,extra_shared_reserve_bytes=12*2**30,threads=2,nice=os.getpriority(os.PRIO_PROCESS,0)))
    if mode=='formal':
        assert f.read(OPS/'pilot.json')['binding']==json.loads(json.dumps(signature))
    with torch.inference_mode():
        for task in TASKS:
            rows=rows_by_task[task]
            selected=rows[:1] if mode=='pilot' else rows
            results[task]=process(task,selected,all_rows[task],w,model,mode)
    f.write_json(OPS/('pilot.json' if mode=='pilot' else 'extraction-done.json'),dict(binding=signature,tasks=results))


if __name__=='__main__':
    os.umask(0o077)
    mode=sys.argv[1]
    if mode not in ('pilot','formal'):raise ValueError(mode)
    with (OPS/'extract.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(mode)
