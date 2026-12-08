"""Subject-level readout and cross-atlas identification."""
import torch
from torch import nn
from torch.nn import functional as F


class AtlasReadout(nn.Module):
    def __init__(self, width, attention, center, scale, output_width=None):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        output_width = width if output_width is None else output_width
        self.project = nn.Sequential(nn.Linear(width, 2 * output_width), nn.GELU(),
                                     nn.Linear(2 * output_width, output_width))
        self.score = None
        if attention:
            self.score = nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, 1, bias=False))
            nn.init.zeros_(self.score[-1].weight)

    def pool(self, nodes):
        if self.score is None:
            return nodes.mean(dim=1)
        weights = self.score(nodes).softmax(dim=1)
        return (weights * nodes).sum(dim=1)

    def forward(self, views, raw=False):
        pooled = torch.stack([self.pool(view) for view in views])
        result = pooled if raw else self.project((pooled - self.center) / self.scale)
        return F.normalize(result, dim=-1)


def pair_scores(embeddings):
    # Each row is a query person; columns enumerate gallery people in identical order.
    scores = torch.einsum("aid,bjd->abij", embeddings, embeddings)
    views = len(embeddings)
    return scores[~torch.eye(views, device=scores.device, dtype=torch.bool)]


def contrastive_loss(scores, temperature):
    pairs, people, _ = scores.shape
    targets = torch.arange(people, device=scores.device).repeat(pairs)
    return F.cross_entropy(scores.reshape(-1, people) / temperature, targets)


def retrieval(scores, temperature, detailed=False):
    people = scores.shape[-1]
    positive = scores.diagonal(dim1=-2, dim2=-1)
    preceding = (scores > positive.unsqueeze(-1)).sum(-1)
    tied = (scores == positive.unsqueeze(-1)).sum(-1)
    hits = ((1 - preceding) / tied).clamp(0, 1)
    rank = 1 + preceding + (tied - 1) / 2
    negative = ~torch.eye(people, dtype=torch.bool, device=scores.device)
    result = {
        "loss": contrastive_loss(scores, temperature).item(),
        "top1": hits.mean().item(),
        "mrr": rank.reciprocal().mean().item(),
        "positive_cosine": positive.mean().item(),
        "other_person_cosine": scores[:, negative].mean().item(),
    }
    if detailed:
        result["direction_top1"] = hits.mean(-1).tolist()
    return result
