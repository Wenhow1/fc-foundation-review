import torch
from ablation import config, extras, graph, model, s


@torch.no_grad()
def check(arm):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    cfg = config(arm)
    net = model(cfg).eval()
    s.configure_encoder(net.encoder, qk_norm=True)
    if arm == 'E14':
        x = torch.tensor([[.25,.75,0.]])
        m = torch.tensor([[.75,0],[.25,0],[1.,1.]])
        actual = extras(arm,x,x!=0,m)
        torch.testing.assert_close(actual, torch.tensor([[(.75*.25*.5**2)**.5,0.]]))
    for cell in s.e.index('base'):
        n = len(s.e.membership(cell,'CAB12',False))
        fc = torch.rand(n,n)*2-1
        fc = (fc+fc.T)/2
        mask = s.grid.edge_mask(fc,.5,11)
        xyz = torch.randn(n,3)
        ij = mask.triu(1).nonzero().T[:,:5]
        a = graph(cfg,cell,fc,mask,xyz)
        for replacement in (-.9,.85):
            b = graph(cfg,cell,fc.masked_fill(mask,replacement),mask,xyz)
            for k in a.fine.keys():
                left,right = a.fine[k],b.fine[k]
                assert torch.equal(left,right) if torch.is_tensor(left) else left == right
            assert torch.equal(net(a,ij),net(b,ij))
    print(arm, 'passed', len(s.e.index('base')), 'cells;', sum(p.numel() for p in net.parameters()),'parameters')
