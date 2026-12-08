"""Read-only J4 seed-11 replay on the original validation pair. Write aggregates only."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

folder = Path(__file__).resolve().parent
source = folder.parent / 'task7-k/cross_train.py'
backend = sys.argv[1]
verify_fix = '--verify-fix' in sys.argv
if verify_fix and not str(folder).startswith('/root/'):
    os.environ['J4_SEED']='12'
archive = source.parent/'J4/input-audit-1204/trainer-before.py'
code = archive if not verify_fix and archive.is_file() else source
assert backend in ('cpu','cuda')
if backend == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
else:
    torch.cuda.set_per_process_memory_fraction(2048 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
sys.argv = [str(source), 'smoke' if backend == 'cpu' else 'train']
setup, separator, _ = code.read_text().partition('if not smoke:torch.cuda.set_per_process_memory_fraction(.85)')
assert separator
ctx = dict(__name__='j4_audit', __file__=str(source))
exec(compile(setup, str(source),'exec'), ctx)
model = ctx['Joint']().to(backend).eval()
prep = ctx['inputs']
sample = ctx['va'][0]
reference = {}
observations = []
mode = ''
def build(cell, fc, xyz, hidden, generator, drop):
    assert torch.equal(hidden, hidden.T)
    if mode == 'visible-positive':
        fc = fc.masked_fill(~hidden, 0.8)
    graph = prep(cell, fc, xyz, hidden, generator, drop)
    atlas, profile, g = graph
    inputs = dict(profile=profile, x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, pool=g.pool, hidden=hidden)
    if mode == 'original':
        reference[cell] = ({k:v.clone() for k,v in inputs.items()}, fc.clone())
    else:
        old, raw = reference[cell]
        changed = fc != raw
        stats=dict(cell=cell,changed_hidden=int((changed & hidden).triu(1).sum()),
                   changed_visible=int((changed & ~hidden).triu(1).sum()),
                   changed_inputs=[k for k,v in inputs.items() if not torch.equal(old[k],v)])
        if mode in ('minus','plus'):
            assert stats['changed_hidden'] and not stats['changed_visible'] and not stats['changed_inputs']
        if mode=='visible-positive':
            assert stats['changed_visible'] and stats['changed_inputs']
        observations.append(stats)
    return graph
ctx['inputs']=build
def diff(x,y):
    z=(x-y).detach().double().abs().cpu()
    return dict(max=float(z.max()),p99=float(torch.quantile(z,.99)),mean=float(z.mean()),changed=int(z.count_nonzero()),n=z.numel())
def predict(label,replacement=None):
    global mode
    mode=label
    observations.clear()
    with torch.inference_mode():
        pred=model(sample,0,replacement)[1]
    return pred, observations.copy()
out=dict(backend=backend,source_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),
         torch_version=str(torch.__version__),runs=[])
if backend=='cuda':
    out.update(device=torch.cuda.get_device_name(),cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
if verify_fix:
    weights=source.parent/('J4' if str(folder).startswith('/root/') else 'J4-s12')/'smoke/epoch_002.pt'
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=False,mmap=True)['model'])
    ctx['inputs']=prep
    with torch.inference_mode():
        out['guard']=ctx['mask_check'](model,sample)
        # A one-ULP input difference must fail even when its output would pass the GPU tolerance.
        def corrupt(*args,**kwargs):
            atlas,profile,g=prep(*args,**kwargs)
            if abs(float(args[1][0,0])+.4)<1e-7:
                profile=profile.clone()
                profile[0,0]=torch.nextafter(profile[0,0],torch.tensor(2.0))
            return atlas,profile,g
        ctx['inputs']=corrupt
        try:ctx['mask_check'](model,sample)
        except AssertionError as exc:
            assert 'changed profile' in str(exc)
        else:raise AssertionError('one-ULP change escaped the exact-input guard')
        out['one_ulp_input_rejected']=True
    (folder/('j4-guard-'+backend+'.json')).write_text(json.dumps(out,indent=1))
    sys.exit(0)
states=['epoch_001','epoch_002']
for state in states:
    weight=source.parent/'J4/smoke'/(state+'.pt')
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=False,mmap=True)['model'])
    for deterministic in ([False,True] if backend=='cuda' else [True]):
        torch.use_deterministic_algorithms(deterministic)
        reference.clear()
        buffers={k:v.detach().clone() for k,v in model.named_buffers()}
        cpu_rng=torch.get_rng_state()
        gpu_rng=torch.cuda.get_rng_state() if backend=='cuda' else None
        ref,_=predict('original')
        rows=[]
        for label,value in [('repeat',None)]*4+[('minus',-.4),('plus',.8),('visible-positive',None)]:
            got,obs=predict(label,value)
            rows.append(dict(condition=label,inputs=obs,output=[diff(x,y) for x,y in zip(ref,got)]))
        buffer_changes=[k for k,v in model.named_buffers() if not torch.equal(v,buffers[k])]
        cpu_rng_moved=not torch.equal(cpu_rng,torch.get_rng_state())
        gpu_rng_moved=backend=='cuda' and not torch.equal(gpu_rng,torch.cuda.get_rng_state())
        out['runs'].append(dict(buffer_changes=buffer_changes,cpu_rng_moved=cpu_rng_moved,gpu_rng_moved=gpu_rng_moved,weight='CPU smoke '+state,deterministic=deterministic,rows=rows))
out['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20 if backend=='cuda' else 0
(folder/('j4-invariance-'+backend+'.json')).write_text(json.dumps(out,indent=1,allow_nan=False))
