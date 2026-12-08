import unittest

import torch

from fcfoundation.pooling import AtlasReadout


class SweepReadoutTest(unittest.TestCase):
    def test_projection_width_stays_fixed(self):
        for width in (16, 32, 64):
            head = AtlasReadout(width, True, torch.zeros(width), torch.ones(width), output_width=32)
            vectors = head([torch.randn(3, n, width) for n in (10, 16)])
            self.assertEqual(tuple(vectors.shape), (2, 3, 32))
            self.assertEqual(head.project[0].out_features, 64)

    def test_existing_32_dimensional_readout_is_compatible(self):
        torch.manual_seed(11)
        old = AtlasReadout(32, True, torch.zeros(32), torch.ones(32))
        torch.manual_seed(11)
        new = AtlasReadout(32, True, torch.zeros(32), torch.ones(32), output_width=32)
        for key, tensor in old.state_dict().items():
            torch.testing.assert_close(tensor, new.state_dict()[key], atol=0, rtol=0)
