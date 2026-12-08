"""Per-scan FC normalization registered in Task 22 §13."""
from functools import lru_cache

import torch

SCALE = 0.1948


@lru_cache(maxsize=32)
def upper(n, device):
    return torch.triu_indices(n,n,offset=1,device=device)


def normalize(fc):
    if fc.ndim!=2 or fc.shape[0]!=fc.shape[1] or not torch.isfinite(fc).all():
        raise ValueError('z-score requires a finite square FC')
    edges = upper(len(fc),fc.device)
    values = fc[edges[0],edges[1]].double()
    sd,mean = torch.std_mean(values,unbiased=False)
    if not sd.isfinite() or sd<=0:
        raise ValueError('z-score requires positive off-diagonal SD')
    out = ((fc.double()-mean)*(SCALE/sd)).to(fc.dtype)
    out.fill_diagonal_(1.)
    return out


def on_input(build):
    def standardized(cell,fc,coords,mask,seed,drop):
        return build(cell,normalize(fc),coords,mask,seed,drop)
    return standardized
