"""Run the original trainers in isolated directories, changing only training inputs."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
import engine as e
import train33
import train38
from v2_pretrain_preflight import edge_mask,seed_for

ROOT=e.FC/'runs/atlas_mask_screen'
HELD={'Glasser379','Shen268'}
class Boundary(Exception): pass


def setup(arm,mode):
    is_hold=arm.startswith('hold')
    source=train33 if is_hold else train38
    name=('V4_11' if arm=='holdV4' else 'V0_11') if is_hold else 'X0'
    parent=ROOT/arm/mode
    dest=parent/name
    if is_hold:
        source.RUN=parent
        original=e.w.views
        def views(row,*rest):
            if row['split']=='train':
                row=dict(row,atlases=[a for a in row['atlases'] if a not in HELD])
                assert row['atlases'] or 'additional' in row
            yield from original(row,*rest)
        e.w.views=views
    else:
        source.ROOT=parent
        fraction={'mask25':.25,'mask75':.75}[arm]
        e.w.mask=lambda r,a,fc,ep:edge_mask(fc,fraction,seed_for(11,[r['dataset'],r['id']],a,'train',ep))
    if mode=='train':return source,name,dest
    if mode=='measure' and not is_hold:return source,name,dest

    cpu=mode=='smoke'
    dev='cpu' if cpu else 'cuda'
    if cpu:
        # The native training loop has explicit CUDA transfers. Route these through
        # CPU only for this isolated smoke process; retain all native math and I/O.
        from torch_geometric.data import Data
        to=torch.Tensor.to
        def smoke_to(self,*args,**kwargs):
            if args and isinstance(args[0],(str,torch.device)) and torch.device(args[0]).type=='cuda':
                args=(torch.device('cpu'),*args[1:])
            if kwargs.get('device') is not None and torch.device(kwargs['device']).type=='cuda':
                kwargs['device']=torch.device('cpu')
            return to(self,*args,**kwargs)
        torch.Tensor.to=smoke_to
        torch.Tensor.cuda=lambda self,*a,**kw:self
        Data.cuda=lambda self,*a,**kw:self
        torch.cuda.get_rng_state=torch.get_rng_state
        torch.cuda.set_rng_state=torch.set_rng_state
        torch.cuda.set_per_process_memory_fraction=lambda *a:None
        from types import SimpleNamespace
        torch.cuda.get_device_properties=lambda *a:SimpleNamespace(total_memory=32*2**30)
        torch.cuda.max_memory_reserved=lambda *a:0
        e.configure=lambda:None
    old_data=e.data
    def data():
        tr,val,cache,tables=old_data()
        data.indices=[i for i,r in enumerate(tr) if r['dataset']=='HCP-YA'][:2]
        return tr,val,cache,tables
    e.data=data
    if is_hold:
        orig_rand=torch.randperm
        def rand(n,*a,**kw):
            return torch.tensor(data.indices) if n==4113 else orig_rand(n,*a,**kw)
        torch.randperm=rand
    else:
        batch=train38.batches
        # First call determines the registered schedule length, subsequent calls
        # supply a real prefix of the exact epoch schedule.
        def sample(g,ep):
            out=batch(g,ep)
            if not getattr(sample,'counted',False):
                sample.counted=True;return out
            return out[:2]
        train38.batches=sample
    @torch.inference_mode()
    def small_eval(m,c,ep,d,cache,tables,rows,seen,internal):
        m.eval()
        a=cache['validation'][0];v=a['views'][-1]
        fc=v['fc'];mask=e.stable.make_mask(a,v,'validation',0)
        xyz=tables[a['subject_key'][0],len(fc)]['true']
        ix=mask.triu(1).nonzero().T
        if c['scales']:
            graph=e.graph(c,'HCP-Aging/'+e.SIZES[len(fc)],fc,mask,xyz).to(dev)
            y=m(graph,ix.to(dev))
        else:
            graph=e.w.prepare_graph(fc,mask,{'true':xyz},'A2').to(dev)
            y=e.w.predict(m,graph,ix.to(dev))
        loss=float((y.cpu()-fc[tuple(ix)]).square().mean());assert np.isfinite(loss)
        return {'E':[0.,0.],'smoke_validation_MSE':loss},{'all':{'MSE':loss}}
    e.evaluate=small_eval
    orig_dump=e.dump
    def dump(p,val):
        orig_dump(p,val)
        if Path(p)==dest/'epochs.json':
            h=val['history'];last=dest/'last.pt'
            ck=torch.load(last,map_location='cpu',weights_only=False)
            assert len(ck['history'])==len(h) and ck['optimizer']['state'] and (dest/'best.pt').exists()
            assert (dest/f"epoch_{len(h):03}.pt").exists() and np.isfinite(h[-1]['v21']['all']['MSE'])
            if not cpu:
                peak=max(e.w.process_mib(),torch.cuda.max_memory_reserved()/2**20+640)
                orig_dump(ROOT/arm/'measure.json',dict(peak_MiB=peak,reserve_mib=int(np.ceil(peak/128))*128+384))
            if not cpu or len(h)>=2:
                raise Boundary()
    e.dump=dump
    return source,name,dest


def main():
    arm,mode=sys.argv[1:]
    torch.set_num_threads(1)
    source,name,d=setup(arm,mode)
    try:
        if source is train33:source.run(name)
        else:source.run(name,'measure' if mode=='measure' else 'train')
    except Boundary:pass
    if mode=='smoke':
        h=json.loads((d/'epochs.json').read_text())['history']
        assert len(h)==2 and h[1]['epoch']==2
        (ROOT/arm/'smoke.ok').write_text('two epochs; validation, optimizer, best and last verified\n')
    if mode=='measure' and source is train38:
        r=json.loads((d/'measure.json').read_text())
        e.dump(ROOT/arm/'measure.json',r)


if __name__=='__main__':main()
