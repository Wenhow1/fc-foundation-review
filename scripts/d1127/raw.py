"""D1024-raw keeps the baseline initialization for every shared weight."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

import design

baseline_config = design.config


def config(arm):
    assert arm == 'D1024-raw'
    return dict(baseline_config('D1024-2L'), architecture=arm,
                raw_sha=design.s.e.sha(Path(__file__)), raw_coordinate_width=15)


class Model(design.Design):
    def __init__(self, cfg):
        super().__init__(cfg)
        inp = self.encoder.input
        old = inp.position
        with torch.random.fork_rng(devices=[]):
            proj = nn.Linear(3, 15)
        with torch.no_grad():
            proj.weight.copy_(old.weight[:15])
            proj.bias.copy_(old.bias[:15])
        inp.position = proj
        inp.statistics = nn.Identity()


if __name__ == '__main__':
    arm, mode = sys.argv[1:]
    if mode == 'leak':
        with patch.object(design, 'config', config), patch.object(design, 'Design', Model):
            design.check(arm)
    else:
        with patch.object(design.s, 'config', config), patch.object(design.s, 'ScreenModel', Model), patch.object(design.s, 'graph', design.graph):
            design.s.run(arm, mode)
