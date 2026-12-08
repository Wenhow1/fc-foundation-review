import unittest

import torch

from fcfoundation.pooling import AtlasReadout, pair_scores, retrieval


class PoolingTests(unittest.TestCase):
    def test_attention_starts_uniform_and_respects_roi_permutations(self):
        torch.manual_seed(11)
        nodes = torch.randn(3, 7, 8)
        readout = AtlasReadout(8, True, torch.zeros(8), torch.ones(8))
        torch.testing.assert_close(readout.pool(nodes), nodes.mean(dim=1))
        with torch.no_grad():
            readout.score[-1].weight.normal_()
        torch.testing.assert_close(readout.pool(nodes[:, torch.randperm(7)]), readout.pool(nodes))

    def test_retrieval_pairs_and_ties(self):
        subjects = torch.eye(4)
        views = torch.stack([subjects, subjects, subjects])
        scores = pair_scores(views)
        self.assertEqual(scores.shape, (6, 4, 4))
        self.assertEqual(retrieval(scores, 0.1)["top1"], 1.0)
        self.assertEqual(retrieval(torch.ones_like(scores), 0.1)["top1"], 0.25)
        swapped = torch.stack([subjects, subjects.roll(1, dims=0)])
        self.assertEqual(retrieval(pair_scores(swapped), 0.1)["top1"], 0.0)
