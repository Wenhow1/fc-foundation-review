"""Task 39 knowledge on the E2 backbone; keep targets outside the prediction path."""
import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
import screen as s
from knowledge import Bank,Knowledge,target,sha
from materials import verify_bank

BASE=s.BASE/'know512'
BANK=s.e.FC/'runs/task39/bank'
FUNC=1.2959257301859828
CONT=.0016602167587368797


def config(arm):
    return {**s.config('E2'),'architecture':arm,'knowledge512_sha':sha(Path(__file__)),
            'selection_sha':sha(BASE/'arms.json'),'material_sha':sha(BANK/'material.json'),
            'lambda_func':FUNC,'lambda_cont':CONT}


def concept_bank(arm):
    material=verify_bank(BANK)
    assert material['files']==json.loads((BASE/'material.json').read_text())['files']
    bag=Bank(BANK,'K1')
    names=[r['domain'] for r in csv.DictReader((BANK/'domains.tsv').open(),delimiter='\t')]
    keep=torch.tensor([names.index(n) for n in json.loads((BASE/'arms.json').read_text())[arm]])
    valid_ids=bag.map_valid.nonzero().flatten().tolist()
    bag.maps=bag.maps[[valid_ids.index(k) for k in keep.tolist() if k in valid_ids]]
    bag.map_valid=bag.map_valid[keep]
    bag.column_order=bag.column_order[keep]
    for field in ('C','groups','r'):
        setattr(bag,field,getattr(bag,field)[keep])
    for field in bag.cells.values():
        setattr(bag,field,getattr(bag,field)[:,keep])
    return bag


class Model(s.ScreenModel):
    def __init__(self,cfg):
        super().__init__({**cfg,'architecture':'E2'})
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(39)
            self.knowledge=Knowledge(512,concept_bank(cfg['architecture']),'K1')

    def encode(self,g):
        x=g.fine.x
        b=self.encoder.input
        h=torch.cat([b.statistics(x[:,:-3]),b.position(x[:,-3:])],1)
        batch=g.fine.edge_index.new_zeros(len(h))
        for layer,norm in zip(self.encoder.layers,self.encoder.norms):
            h=norm(layer(h,g.fine.edge_index,batch,edge_attr=g.fine.edge_attr))
        return h

    def decode_nodes(self,h,cell,edges):
        post=self.knowledge.nodes(h,cell)
        u,v=post[edges[0]],post[edges[1]]
        return self.encoder.decoder(torch.cat([u+v,(u-v).abs(),u*v],1)).flatten()

    def forward(self,g,edges):
        return self.decode_nodes(self.encode(g),g.fine.cell,edges)


def graph(c,cell,fc,mask,xyz):
    g=s.graph({**c,'architecture':'E2'},cell,fc,mask,xyz)
    g.fine.cell=cell
    return g


def losses(net,g,edges,y):
    h=net.encode(g)
    cell=g.fine.cell
    pred=net.decode_nodes(h,cell,edges)
    expected,valid=target(net.knowledge.bank.weights(cell),edges,y)
    actual=net.knowledge.functional_prediction(h,cell)
    aux=F.mse_loss(actual[valid],expected[valid]) if valid.any() else actual.sum()*0
    return F.mse_loss(pred,y)+FUNC*aux


@torch.no_grad()
def check(arm):
    torch.set_num_threads(1)
    c=config(arm);torch.manual_seed(11);m=Model(c)
    s.configure_encoder(m.encoder,qk_norm=True)
    torch.manual_seed(11);ref=s.ScreenModel(s.config('E2'));s.configure_encoder(ref.encoder,qk_norm=True)
    m.eval();ref.eval()
    for cell in s.e.index('base'):
        n=len(s.e.membership(cell,'CAB12',False));fc=torch.rand(n,n);fc=(fc+fc.T)/2
        mask=s.grid.edge_mask(fc,.5,11);xyz=torch.randn(n,3);edges=mask.triu(1).nonzero().T[:,:8]
        orig=graph(c,cell,fc,mask,xyz)
        assert torch.equal(m(orig,edges),ref(orig,edges))
        with torch.random.fork_rng(devices=[]):
            m.knowledge.output.weight.normal_(std=.01)
        for val in (-.9,.85):
            after=graph(c,cell,fc.masked_fill(mask,val),mask,xyz)
            assert torch.equal(m(after,edges),m(orig,edges))
            for key in orig.fine.keys():
                a,b=orig.fine[key],after.fine[key]
                assert torch.equal(a,b) if torch.is_tensor(a) else a==b
        m.knowledge.output.weight.zero_()
    print(arm,'26 cells passed; parameters',sum(p.numel() for p in m.parameters()))


if __name__=='__main__':
    arm,mode=sys.argv[1:]
    if mode=='leak':check(arm)
    else:
        import knowledge_grid as grid
        with patch.object(grid,'ROOT',s.BASE),patch.object(grid,'config',config),patch.object(s.e,'graph',graph),patch.object(s.e,'build_model',Model):
            grid.run(arm,mode)
