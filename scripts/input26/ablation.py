"""Input-only extensions to the archived E2 architecture."""
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn
import screen as s

DIMS = dict(E13=502, E14=1966, E15=1473, E16=1483, E17=1488)
REF = s.BASE / 'input26' / 'train-reference.pt'
def config(arm):
    cfg = s.config('E2')
    cfg.update(architecture=arm, statistics_dim=DIMS[arm], input_sha=s.e.sha(Path(__file__)))
    if arm == 'E17':
        cfg['reference_sha'] = s.e.sha(REF)
    return cfg


def columns(arm):
    if arm == 'E13':
        return [*range(493), *range(1469, 1478)]
    if arm == 'E15':
        return list(range(5, 1478))
    return list(range(1478))


def model(cfg):
    arm = cfg['architecture']
    base = s.ScreenModel({**cfg, 'architecture':'E2'})
    layer = base.encoder.input.statistics
    keep = columns(arm)
    with torch.random.fork_rng(devices=[]):
        new = nn.Linear(DIMS[arm], layer.out_features)
    with torch.no_grad():
        new.weight[:, :len(keep)].copy_(layer.weight[:, keep])
        new.bias.copy_(layer.bias)
    base.encoder.input.statistics = new
    return base


def eigen(matrix):
    matrix = matrix.abs().double()
    matrix.fill_diagonal_(1)
    vec = torch.linalg.eigh(matrix).eigenvectors[:, -10:].flip(1)
    pivots = vec[vec.abs().argmax(0), torch.arange(10)]
    return vec * torch.where(pivots < 0, -1, 1)


def reference_bank():
    torch.set_num_threads(1)
    if REF.exists():
        return
    train, _, _, _ = s.e.data()
    total, count = {}, {}
    seen = set()
    for row in train:
        assert row['split'] == 'train'
        for atlas, fc, _ in s.e.w.views(row, s.e.DATA, seen):
            if atlas not in total:
                total[atlas] = torch.zeros_like(fc, dtype=torch.float64)
                count[atlas] = torch.zeros_like(fc, dtype=torch.int32)
            total[atlas] += torch.where(torch.isfinite(fc), fc, 0).double()
            count[atlas] += torch.isfinite(fc).int()
    tmp = REF.with_suffix('.tmp')
    torch.save((total, count), tmp)
    tmp.replace(REF)


@lru_cache(None)
def bank():
    return torch.load(REF, map_location='cpu', weights_only=True)


@lru_cache(None)
def group_vector(atlas):
    total, count = bank()
    return eigen(total[atlas] / count[atlas].clamp_min(1))


def training_views(original):
    cache = {}
    def views(row, *args):
        for atlas, fc, xyz in original(row, *args):
            if row['split'] != 'train':
                yield atlas, fc, xyz
                continue
            key = row['dataset'], row['id'], atlas
            if key not in cache:
                total, count = bank()
                valid = torch.isfinite(fc)
                summed = total[atlas] - torch.where(valid, fc, 0).double()
                cache[key] = eigen(summed / (count[atlas]-valid.int()).clamp_min(1)).float()
            fc._training_reference = cache[key]
            yield atlas, fc, xyz
    return views


def extras(arm, values, visible, membership=None, reference=None):
    x = values.double()
    v = visible.double()
    count = v.sum(1).clamp_min(1)
    if arm == 'E14':
        m = membership.double()
        den = v @ m
        divisor = torch.where(den > 0, den, 1)
        variance = (x.square() @ m) / divisor - ((x @ m) / divisor).square()
        return variance.clamp_min(0).sqrt().float()
    if arm == 'E16':
        strength = x.abs().sum(1) / count
        neighbours = strength.expand_as(x)
        avg = (v @ strength) / count
        std = ((v * (neighbours - avg[:, None]).square()).sum(1) / count).sqrt()
        lo = neighbours.masked_fill(~visible, torch.inf).amin(1)
        hi = neighbours.masked_fill(~visible, -torch.inf).amax(1)
        return torch.stack([strength, lo.nan_to_num(posinf=0), hi.nan_to_num(neginf=0), avg, std], 1).float()
    mean = x.sum(1)/count
    completed = torch.where(visible, x, (mean[:, None]+mean[None, :])/2)
    vec = eigen(completed)
    agreement = ((vec-vec.mean(0))*(reference-reference.mean(0))).sum(0)
    return (vec*torch.where(agreement < 0, -1, 1)).float()


def graph(cfg, cell, fc, mask, xyz):
    g = s.graph({**cfg, 'architecture':'E2'}, cell, fc, mask, xyz)
    arm = cfg['architecture']
    features = g.fine.x[:, columns(arm)]
    if arm in ('E14','E16','E17'):
        i, j = g.fine.edge_index
        v = torch.zeros_like(fc, dtype=torch.bool)
        v[i,j] = True
        x = torch.zeros_like(fc)
        x[i,j] = g.fine.edge_attr.flatten()
        membership = None
        reference = None
        if arm == 'E14':
            membership = torch.cat([s.e.membership(cell,k,False) for k in cfg['scales']], 1)
        if arm == 'E17':
            reference = getattr(fc, '_training_reference', None)
            if reference is None:
                reference = group_vector(cell.split('/')[1])
        features = torch.cat([features, extras(arm,x,v,membership,reference)],1)
    assert features.shape == (len(fc),DIMS[arm])
    g.fine.x = torch.cat([features, xyz],1)
    return g


def run(arm, mode):
    if mode == 'reference':
        return reference_bank()
    if mode == 'leak':
        from check_inputs import check
        return check(arm)
    with ExitStack() as stack:
        if arm == 'E17':
            stack.enter_context(patch.object(s.e.w,'views',training_views(s.e.w.views)))
        for obj,key,value in [(s.grid,'ROOT',s.BASE),(s.grid,'config',config),(s.e,'build_model',model),(s.e,'graph',graph)]:
            stack.enter_context(patch.object(obj,key,value))
        s.grid.run(arm,mode)


if __name__ == '__main__':
    # Tests import this module by name and must share the same reference state.
    sys.modules['ablation'] = sys.modules[__name__]
    run(*sys.argv[1:])
