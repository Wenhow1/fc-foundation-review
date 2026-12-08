"""Single-responsibility changes to the registered regional design-Clean model."""
import torch
from torch import nn

ARMS = ("profile-mask-only", "network-mask-only", "profile-width-768")


def make_model(arm):
    from formal_bn import FormalBN
    model = FormalBN("full", "region")
    model.arm = arm
    if arm == "profile-width-768":
        model.network = nn.Linear(497, 240)
        model.profiles = nn.ModuleDict({
            atlas: nn.Linear(layer.in_features, 768, bias=False)
            for atlas, layer in model.profiles.items()
        })
    return model


def training_view(arm, cell, fc, xyz, hidden, generator):
    from v2_model import inputs
    if arm == "profile-mask-only":
        atlas, profile, graph = inputs(cell, fc, xyz, hidden, generator, False)
        profile.masked_fill_(torch.rand(profile.shape, generator=generator) < .2, 0.)
        profile.fill_diagonal_(1.)
        return atlas, profile, graph
    atlas, profile, graph = inputs(cell, fc, xyz, hidden, generator, True)
    if arm == "network-mask-only":
        # The network draws in inputs follow the profile draws, as in the full arm.
        # Reconstruct only the visible profile while preserving those network draws.
        profile = torch.where(hidden, 0., fc)
        profile.fill_diagonal_(1.)
    return atlas, profile, graph
