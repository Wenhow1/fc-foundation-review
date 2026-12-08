"""Fusion in the embedding space; indices identify available atlas views."""
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F


class AtlasFusion(nn.Module):
    def __init__(self, atlas_count, learned):
        super().__init__()
        logits = torch.zeros(atlas_count)
        if learned:
            self.logits = nn.Parameter(logits)
        else:
            self.register_buffer("logits", logits)

    def forward(self, views, indices):
        if not indices or len(set(indices)) != len(indices) or len(indices) != views.shape[-2]:
            raise ValueError("Each available view needs one unique atlas index")
        if min(indices) < 0 or max(indices) >= len(self.logits):
            raise ValueError("Unknown atlas index")
        weights = self.logits[list(indices)].softmax(0)
        return F.normalize((views * weights[:, None]).sum(-2), dim=-1)


def subsets(count):
    return [indices for size in range(1, count + 1) for indices in combinations(range(count), size)]


def all_embeddings(model, scans, masks):
    return torch.stack([model(scans[..., list(ids), :], ids) for ids in masks], dim=1)


def bidirectional_scores(queries, galleries):
    forward = queries[0] @ galleries[1].transpose(-2, -1)
    backward = queries[1] @ galleries[0].transpose(-2, -1)
    return torch.stack([forward, backward], dim=1)


def losses(scores, temperature):
    people = scores.size(-1)
    logits = scores.reshape(-1, people) / temperature
    labels = torch.arange(people).repeat(logits.shape[0] // people)
    return F.cross_entropy(logits, labels, reduction="none").reshape(scores.shape[:-1]).mean((1, 2))


def metrics(scores, temperature):
    positive = scores.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
    higher = (scores > positive).sum(-1)
    tied = (scores == positive).sum(-1)
    hits = ((1 - higher) / tied).clamp(0, 1)
    ranks = 1 + higher + (tied - 1) / 2
    return {"top1": hits.mean((1, 2)), "mrr": ranks.reciprocal().mean((1, 2)),
            "loss": losses(scores, temperature)}
