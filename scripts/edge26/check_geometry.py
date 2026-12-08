"""Audit four-column GINE inputs against a per-edge calculation on each geometry."""
import torch
from edges import config, graph, s

torch.set_num_threads(1)
torch.manual_seed(11)
cfg=config('E20')
for cell in s.e.index('base'):
    memberships=torch.cat([s.e.membership(cell,k,False) for k in cfg['scales']],1)
    n=len(memberships)
    fc=torch.rand(n,n)*2-1
    fc=(fc+fc.T)/2
    xyz=torch.randn(n,3)
    mask=s.grid.edge_mask(fc,.5,11)
    g=graph(cfg,cell,fc,mask,xyz).fine
    for q in torch.linspace(0,len(g.edge_attr)-1,17).long():
        i,j=g.edge_index[:,q]
        a,b=memberships[i].double(),memberships[j].double()
        den=a.norm()*b.norm()
        cos=(a@b)/den if den>0 else 0.
        expected=torch.tensor([fc[i,j],abs(fc[i,j]),(xyz[i]-xyz[j]).norm(),cos],dtype=torch.float32)
        torch.testing.assert_close(g.edge_attr[q],expected)
print('E20 26 geometries passed per-edge distance and cosine reference')
