"""TV-B changes training pairs only; both validation paths stay in the signed B11 trainer."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent
T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from v2_train import Clean,seed
index_path=D/'index.private.json'
index=json.loads(index_path.read_bytes())
class TemporalClean(Clean):
    def pair(self,key,epoch,arm):
        if key not in index:return super().pair(key,epoch,arm)
        rng=np.random.RandomState(seed(11,key,epoch,'TV-B'))
        atlas=str(rng.choice(sorted(index[key])))
        filename=str(rng.choice(sorted(index[key][atlas])))
        x=np.load(D/'series'/filename,allow_pickle=False)
        xyz=next(xyz for a,_,xyz in self.views(key) if a==atlas)
        half=len(x)//2
        result=[]
        for side,window in enumerate((x[:half],x[half:])):
            fc=torch.from_numpy(np.corrcoef(window.T).astype('float32'))
            assert fc.isfinite().all() and len(fc)==len(xyz)
            example=self.example(key,(atlas,fc,xyz),epoch,side,arm)
            if mode=='smoke':
                (_,profile,graph),ij,y=example
                assert torch.equal(fc[tuple(ij)],y) and not profile[tuple(ij)].any()
                edges=graph.edge_index
                hidden=torch.zeros_like(fc,dtype=torch.bool);hidden[tuple(ij)]=True
                assert not hidden[tuple(edges)].any() and not hidden.T[tuple(edges)].any()
            result.append(example)
        if mode=='smoke':
            left,right=[e[1] for e in result]
            n=x.shape[1]
            left_edges=set((left[0]*n+left[1]).tolist())
            right_edges=set((right[0]*n+right[1]).tolist())
            assert not left_edges==right_edges
            audit=dict(epoch=epoch,frames=len(x),split=half,atlas=atlas,
                       masked_first=len(left_edges),masked_second=len(right_edges),
                       masked_first_visible_second=len(left_edges-right_edges),
                       masked_second_visible_first=len(right_edges-left_edges))
            (D/f'mask-audit-{epoch}.json').write_text(json.dumps(audit))
        return result
job,mode=sys.argv[1:3];assert job=='TV-B' and mode in ('train','measure','smoke')
src=(T/'v2_train.py').read_text()
for old,new in [
    ('data=Clean()', 'data=TemporalClean()'),
    ('    if args.arm in DESIGN_PROBES + SCHOOL_PROBES:',"    assert len(data.train)==3717 and len(data.validation)==191 and len(index)==1555 and set(index)<=set(data.train) and not set(index).intersection(data.validation)\n    if args.arm in DESIGN_PROBES + SCHOOL_PROBES:"),
    ('d=isolated_directory(args,original) if repairing else original',"d=D.parent/'task9/jobs/TV-B'/args.mode;cfg.update(tv_index=digest(index_path),tv_code=digest(D/'temporal.py'))"),
    ("keys=[k for k in keys if k.startswith('ABIDE-I/')][:2]+[k for k in keys if k.startswith('ABIDE-II/')][:2]", "keys=[next(k for k in data.train if k in index),next(k for k in data.train if k not in index)]")
]:
    assert src.count(old)==1,old
    src=src.replace(old,new)
if mode!='smoke':
    torch.cuda.set_per_process_memory_fraction(min(1,(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory))
sys.argv=[str(T/'v2_train.py'),mode,'--stable','--cohort','design-clean','--arm','full','--seed','11','--decoder','tanh','--batch','16','--through',os.environ.get('THROUGH','20')]
exec(compile(src,str(T/'v2_train.py'),'exec'),dict(globals(),__file__=str(T/'v2_train.py')))
