"""Use J0 for the completed K1 checkpoint on its source host."""
import sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'task7-j'))
from native import run
p=D/'K1/train'
while not (p/'done.json').exists():
    if (p/'status.json').exists():sys.exit(0)
    time.sleep(45)
run(p,'new')
