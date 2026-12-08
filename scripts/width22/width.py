"""Width-only E2 comparison. Keep the original E2 checkpoint implementation binding."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import screen

base_config = screen.config


def config(arm):
    assert arm == 'E22'
    c = base_config('E2')
    assert (c['width'], c['layers'], c['heads'], c['seed']) == (512, 2, 8, 11)
    assert c['cosine'] and c['qk_norm'] and c['mask_fraction'] == .5
    return dict(c, architecture=arm, width=1024, statistics_width=768, coordinate_width=256,
                width_sha=screen.e.sha(Path(__file__)))


def run(mode):
    engine = screen.e
    write = engine.dump
    stats = screen.BASE / 'E22' / mode / 'resources.json'
    previous = engine.read(stats) if stats.is_file() else {}

    def record(path, data):
        if mode == 'train' and path.name in ('epochs.json', 'pace.json'):
            actual = engine.w.process_mib()
            observed = max(actual, previous.get('observed_process_MiB', 0))
            previous.update(gpu=torch.cuda.get_device_name(), observed_process_MiB=observed,
                            allocated_peak_MiB=max(previous.get('allocated_peak_MiB', 0), torch.cuda.max_memory_allocated()/2**20),
                            reserved_peak_MiB=max(previous.get('reserved_peak_MiB', 0), torch.cuda.max_memory_reserved()/2**20))
            write(stats, previous)
        write(path, data)

    with patch.object(screen, 'config', config), patch.object(engine, 'dump', record):
        screen.run('E22', mode)


if __name__ == '__main__':
    run(sys.argv[1])
