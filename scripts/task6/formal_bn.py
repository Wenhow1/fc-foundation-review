"""Global and regional SimSiam objectives with the batch-16 diagnostic's heads."""
import torch
from torch.nn import functional as F

from anticollapse import Contrast


class FormalBN(Contrast):
    def __init__(self, arm, method="bn"):
        super().__init__(method, arm)

    def objective(self, examples, weight):
        views, pairs, targets = zip(*examples)
        h = self.encode(views)
        reconstruction = torch.stack([self.reconstruct(x, ij, y)
                                      for x, ij, y in zip(h, pairs, targets)]).mean()
        x, valid = self.pooled(views, h, [v[2].atlas_dataset for v in views])
        za, pa, _ = self.apply_heads(x[::2], valid[::2])
        zb, pb, _ = self.apply_heads(x[1::2], valid[1::2])
        shared = valid[::2] & valid[1::2]
        if not shared.any(1).all():
            raise ValueError("No common region for a pair of views")
        cosine = -.5 * (F.cosine_similarity(pa, zb.detach(), dim=-1) +
                        F.cosine_similarity(pb, za.detach(), dim=-1))
        sim = ((cosine * shared).sum(1) / shared.sum(1)).mean()
        z = torch.stack((za, zb), dim=1).flatten(0,1)
        z = F.normalize(z.detach(), dim=-1).masked_fill(~valid[:,:,None],float("nan"))
        return reconstruction + weight * sim, reconstruction, sim, z
