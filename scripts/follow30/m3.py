"""D512 with 25% scattered training masks; fixed validation panels stay unchanged."""
import sys
from pathlib import Path
from unittest.mock import patch
import design

base_config = design.config
edge_mask = design.s.grid.edge_mask

def config(arm):
    assert arm == 'M3'
    return dict(base_config('D512-2L'), architecture=arm, train_mask_fraction=.25,
                m3_sha=design.s.e.sha(Path(__file__)))

def training_mask(fc, fraction, seed):
    assert fraction == .5
    return edge_mask(fc, .25, seed)

if __name__ == '__main__':
    arm, mode = sys.argv[1:]
    with patch.object(design.s.grid, 'edge_mask', training_mask):
        if mode == 'leak':
            with patch.object(design, 'config', config):
                design.check(arm)
        else:
            with patch.object(design.s, 'config', config),patch.object(design.s,'graph',design.graph),patch.object(design.s,'ScreenModel',design.Design):
                design.s.run(arm,mode)
