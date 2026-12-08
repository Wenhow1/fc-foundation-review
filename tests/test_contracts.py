import unittest
import torch
from fcfoundation.model import SharedGPS,build_graph,edge_mask,reconstruction_loss,subject_balanced_loss
from fcfoundation.data import collate_subjects

def example(n=12,seed=4):
    g=torch.Generator().manual_seed(seed)
    x=torch.randn(n,30,generator=g);a=torch.corrcoef(x)
    return a,edge_mask(a,seed=seed)

FIT_METRICS = {}

class Contracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11);torch.set_num_threads(1)
        self.model=SharedGPS().eval()
    def test_variable_sizes_shared_parameters(self):
        before=sum(p.numel() for p in self.model.parameters())
        graphs=[build_graph(*example(n)) for n in [116,246,416]]
        with torch.no_grad():ys=self.model(graphs)
        self.assertEqual([list(y.shape) for y in ys],[[116,116],[246,246],[416,416]])
        self.assertEqual(before,sum(p.numel() for p in self.model.parameters()))
        for y in ys:torch.testing.assert_close(y,y.T)
    def test_mask_leakage(self):
        a,m=example();b=a.clone();b[m]=-a[m]
        ga,gb=build_graph(a,m),build_graph(b,m)
        for key in ['x','edge_index','edge_attr']:torch.testing.assert_close(ga[key],gb[key],rtol=0,atol=0)
        with torch.no_grad():ya,yb=self.model([ga,gb])
        torch.testing.assert_close(ya,yb)
        pa=torch.zeros_like(a);b[m]=0.9
        self.assertNotAlmostEqual(reconstruction_loss(pa,a,m).item(),reconstruction_loss(pa,b,m).item())
    def test_permutation(self):
        a,m=example();p=torch.randperm(len(a))
        with torch.no_grad():y,z=self.model([build_graph(a,m),build_graph(a[p][:,p],m[p][:,p])])
        torch.testing.assert_close(y[p][:,p],z,atol=2e-6,rtol=2e-5)
    def test_batch_isolation(self):
        a,m=example();b,k=example(17,7)
        with torch.no_grad():alone=self.model([build_graph(a,m)])[0];batched=self.model([build_graph(a,m),build_graph(b,k)])[0]
        torch.testing.assert_close(alone,batched,atol=2e-6,rtol=2e-5)
    def test_missing_and_single_views(self):
        samples=[{'subject_key':('synthetic',str(i)),'split':'UNASSIGNED','views':[{'fc':torch.eye(n)} for n in sizes]} for i,sizes in enumerate([[5],[7,9,11]])]
        b=collate_subjects(samples);self.assertEqual(b['view_owner'].tolist(),[0,1,1,1])
        self.assertEqual(subject_balanced_loss([torch.tensor(2.),torch.tensor(4.),torch.tensor(6.)],[0,1,1]).item(),3.5)
        with self.assertRaises(ValueError):collate_subjects([samples[0],samples[0]])
    def test_invalid_regions_and_mask(self):
        a,m=example();a[0,1]=a[1,0]=float('nan');m[0,1]=m[1,0]=False
        g=build_graph(a,m);self.assertTrue(torch.isfinite(g.x).all())
        m[0,1]=m[1,0]=True
        with self.assertRaises(ValueError):build_graph(a,m)
        a,m=example();m[0,0]=True
        with self.assertRaises(ValueError):build_graph(a,m)
    def test_small_sample_fit(self):
        a,m=example(8);g=build_graph(a,m);net=SharedGPS(width=16,layers=1,heads=2)
        opt=torch.optim.Adam(net.parameters(),lr=0.003)
        initial=reconstruction_loss(net([g])[0],a,m).item()
        for _ in range(160):
            opt.zero_grad();loss=reconstruction_loss(net([g])[0],a,m);loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None));opt.step()
        final=reconstruction_loss(net([g])[0],a,m).item()
        self.assertLess(final,initial*0.5)
        FIT_METRICS.update(initial=initial, final=final, steps=160, data='synthetic')
        print(f'SYNTHETIC_FIT initial={initial:.8f} final={final:.8f}')

if __name__=='__main__':unittest.main(verbosity=2)
