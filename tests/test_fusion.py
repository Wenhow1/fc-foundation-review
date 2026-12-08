import unittest

import torch

from fcfoundation.fusion import AtlasFusion, all_embeddings, bidirectional_scores, metrics, subsets


class FusionTests(unittest.TestCase):
    def test_observed_views_only_and_order(self):
        values = torch.randn(4, 3, 8)
        model = AtlasFusion(5, True)
        torch.testing.assert_close(model(values, [0,2,4]), torch.nn.functional.normalize(values.mean(1)))
        with torch.no_grad():
            model.logits.copy_(torch.tensor([-1.,7.,3.,4.,0.]))
        torch.testing.assert_close(model(values, [0,2,4]), model(values[:,[2,0,1]], [4,0,2]))
        single = model(values[:,:1], [0])
        torch.testing.assert_close(single, torch.nn.functional.normalize(values[:,0]))
        with self.assertRaises(ValueError):
            model(values[:,:0], [])

    def test_independent_scan_target(self):
        first = torch.eye(4).unsqueeze(1)
        paired = torch.stack([first, first.roll(1, dims=0)])
        both = all_embeddings(AtlasFusion(1, False), paired, subsets(1))
        self.assertEqual(metrics(bidirectional_scores(both,both),0.1)["top1"].item(), 0.)
        self.assertEqual(len(subsets(5)), 31)
