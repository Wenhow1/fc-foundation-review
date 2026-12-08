"""Additional registered arms without changing bindings of already-running screen models."""
import hashlib
from unittest.mock import patch
from contextlib import ExitStack
import torch
import screen as s
from model23 import prepare
from pathlib import Path
import sys

HELD={'Glasser379','Shen268'}
def config(arm):
    c=s.config({'E10':'E2','E10b':'E2','E11':'E1','E12':'E6'}[arm])
    c.update(architecture=arm,extension_sha=s.e.sha(Path(__file__)))
    if arm in ('E10','E10b'):
        tail=['CAB12']+(['Yeo7_strict','Yeo17_strict'] if arm=='E10b' else [])
        sizes=[116,254]+[s.e.WIDTHS[k] for k in tail]
        c.update(scales=['Schaefer100','TianS1','Schaefer200','TianS4']+tail,scale_sizes=sizes,statistics_dim=5+3*sum(sizes)+len(sizes))
    if arm=='E11':c.update(width=1024,statistics_width=768,coordinate_width=256)
    return c

def model(c):
    # The base implementation routes E6 through the per-atlas profile branch.
    return s.ScreenModel({**c,'architecture':'E6' if c['architecture']=='E12' else 'E2'})

def graph(c,cell,fc,mask,xyz,drop=False,adapted=False):
    if c['architecture'] in ('E10','E10b'):
        m=[s.e.membership(cell,k,False) for k in c['scales']]
        return prepare(fc,mask,xyz,[torch.cat(m[:2],1),torch.cat(m[2:4],1),*m[4:]],'M1')
    profile=c['architecture']=='E12'
    g=s.graph({**c,'architecture':'E6' if profile else 'E2'},cell,fc,mask,xyz)
    if profile and (drop or (g.fine.atlas in HELD and not adapted)):g.fine.profile.zero_()
    return g

def run(arm,mode):
    c=config(arm)
    if mode=='leak':
        torch.set_num_threads(1);m=model(c).eval();s.configure_encoder(m.encoder,qk_norm=True)
        with torch.no_grad():
            for cell in s.e.index('base'):
                n=len(s.e.membership(cell,'CAB12',False));fc=torch.rand(n,n);fc=(fc+fc.T)/2
                mask=s.grid.edge_mask(fc,.5,11);xyz=torch.randn(n,3);ij=mask.triu(1).nonzero().T[:,:5]
                a=graph(c,cell,fc,mask,xyz,adapted=True);b=graph(c,cell,fc.masked_fill(mask,-.88),mask,xyz,adapted=True)
                for key in a.fine.keys():
                    x,y=a.fine[key],b.fine[key];assert torch.equal(x,y) if torch.is_tensor(x) else x==y
                assert torch.equal(m(a,ij),m(b,ij))
        return
    step=[0];orig_lr=s.grid.learning_rate;orig_views=s.e.w.views;orig_eval=s.e.evaluate
    def lr(t,*args):step[0]=t;return orig_lr(t,*args)
    def views(row,*args):
        if arm=='E12' and row['split']=='train':
            row={**row,'atlases':[a for a in row['atlases'] if a not in HELD]}
            assert row['atlases'] or 'additional' in row
        yield from orig_views(row,*args)
    def training_graph(c,cell,*args):
        off=arm=='E12' and step[0]>0 and int.from_bytes(hashlib.sha256(f'11|profile|{step[0]}'.encode()).digest()[:8],'big')<.30*2**64
        return graph(c,cell,*args,drop=off)
    def evaluate(m,c,*args):
        with patch.object(s.e,'graph',graph):return orig_eval(m,c,*args)
    with ExitStack() as st:
        for obj,k,v in [(s.grid,'ROOT',s.BASE),(s.grid,'config',config),(s.grid,'learning_rate',lr),(s.e.w,'views',views),(s.e,'build_model',model),(s.e,'graph',training_graph),(s.e,'evaluate',evaluate)]:
            st.enter_context(patch.object(obj,k,v))
        s.grid.run(arm,mode)
if __name__=='__main__':run(*sys.argv[1:])
