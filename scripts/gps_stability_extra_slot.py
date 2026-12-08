"""Admit only a pending seed-13 run on a specified GPU, using the shared training lock."""
import os,sys
from pathlib import Path
from gps_capacity_queue import gpu_state,CARDS
from gps_stability_run import guarded_train
setting=sys.argv[1];card=os.environ['CUDA_VISIBLE_DEVICES']
assert setting in ('S1','S2') and card in CARDS
free,own,used=gpu_state(card)
if free<4050 or used+3200>10500 or own>=6:
    raise SystemExit(f'Not admitted: {free=} {own=} {used=}')
print(f'{setting} seed 13 | {card} | free={free} MiB, own={used} MiB',flush=True)
guarded_train(setting,13)
