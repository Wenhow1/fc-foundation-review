"""Two teacher-requested single-factor comparisons on the same design-Clean roster."""
from torch import nn
import torch

ARMS = ("profile-mask-30", "pretrain-1L")


def make_model(arm):
    from formal_bn import FormalBN
    if arm not in ARMS:
        raise ValueError(arm)
    model = FormalBN("full", "region")
    model.arm = arm
    if arm == "pretrain-1L":
        # Initialize in baseline order so that the retained layer and both heads match exactly.
        model.layers = nn.ModuleList([model.layers[0]])
        model.norms = nn.ModuleList([model.norms[0]])
    return model


def training_view(arm, cell, fc, xyz, hidden, generator):
    from v2_model import inputs
    if arm != "profile-mask-30":
        return inputs(cell, fc, xyz, hidden, generator, True)
    # Use the baseline draw for both branches. A higher threshold hides a nested
    # subset of the same visible profile entries and leaves every network draw intact.
    profile_rng = torch.Generator()
    profile_rng.set_state(generator.get_state())
    atlas, profile, graph = inputs(cell, fc, xyz, hidden, generator, True)
    profile.masked_fill_(torch.rand(profile.shape, generator=profile_rng) < .30, 0.)
    profile.fill_diagonal_(1.)
    return atlas, profile, graph
