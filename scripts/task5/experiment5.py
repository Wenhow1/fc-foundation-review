import sys,random
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import torch
import design, pilot, knowledge_grid
s=design.s
from train import seal as checkpoint_links
def config(arm):
    base,num=arm.rsplit('-seed',1);seed=int(num)
    assert (base=='Mask75' and seed in (11,12,13)) or (base in ('KFull','KSelect','KRandom') and seed in (12,13))
    c=design.config('D512-2L') if base=='Mask75' else pilot.config(base)
    if base=='Mask75':c=dict(c,mask_fraction=.75)
    return dict(c,seed=seed,task5_code=s.e.sha(Path(__file__)))


def model(c):
    seed=c['seed'];torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    return design.Design(c) if 'design_sha' in c else pilot.Model(c)


def run(arm,mode):
    cfg=config(arm);knowledge='knowledge512_sha' in cfg
    graph=pilot.graph if knowledge else design.graph
    grid=knowledge_grid if knowledge else s.grid
    seed_for=grid.seed_for
    if mode=='leak':
        torch.set_num_threads(1);net=model(cfg).eval();s.configure_encoder(net.encoder,qk_norm=True)
        with torch.no_grad():
            if knowledge:net.knowledge.output.weight.normal_(std=.01)
            for cell in s.e.index('base'):
                n=len(s.e.membership(cell,'CAB12',False));fc=torch.rand(n,n);fc=(fc+fc.T)/2
                mask=grid.edge_mask(fc,cfg['mask_fraction'],11);ij=mask.triu(1).nonzero().T[:,:8];xyz=torch.rand(n,3)
                a,b=[graph(cfg,cell,fc.masked_fill(mask,v),mask,xyz) for v in (-.9,.85)]
                for key in a.fine.keys():
                    x,y=a.fine[key],b.fine[key];assert torch.equal(x,y) if torch.is_tensor(x) else x==y
                assert torch.equal(net(a,ij),net(b,ij))
        print(arm,'passed 26 cells',flush=True);return
    with ExitStack() as st:
        for obj,k,v in [(grid,'ROOT',s.BASE),(grid,'config',lambda _:cfg),(s.e,'build_model',model),(s.e,'graph',graph),
                         (grid,'seed_for',lambda _,person,atlas,phase,epoch:seed_for(cfg['seed'],person,atlas,phase,epoch)),
                         (grid,'seal',lambda dest,epoch,best,keep_each=False:checkpoint_links(dest,epoch,best,mode=='smoke'))]:
            st.enter_context(patch.object(obj,k,v))
        grid.run(arm,mode)
if __name__=='__main__':run(*sys.argv[1:])
