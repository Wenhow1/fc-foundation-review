from pathlib import Path
import os
from fcfoundation.paths import data_root

GRID = {"C0":(256,3,.0005), "C1":(384,4,.0005), "C2":(384,6,.0005),
        "C3":(512,4,.0005), "C4":(512,6,.0005), "C5":(512,4,.00025)}
ORDER = ("C0","C3","C2","C5","C1","C4")
DATA = data_root()/"task21_scale/v21"
RUN = Path(os.environ["FC_SCALE_RUN"])
RELEASE = RUN/"aggregate"


def config(arm):
    w,l,lr = GRID[arm]
    return dict(arm="A2",width=w,layers=l,heads=8,seed=11,lr=lr)
