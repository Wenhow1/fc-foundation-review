import json
import os
import tempfile
from pathlib import Path

FC = Path(os.environ.get("FC30_FC","/root/autodl-tmp/fc"))
RUN = Path(os.environ.get("FC30_RUN",FC/"runs/task30"))
REPO = Path(__file__).resolve().parents[2]
PRIVATE = RUN/"private"
OUTPUT = RUN/"reports/downstream_gpu_v1"
PUBLIC = REPO/"configs/downstream"
TASKS = ("asd","adhd","sz_cobre","sz_ucla","sz_pooled")
MODELS = ("probe","finetune","scratch","brainnetcnn","bnt","braingnn")
BASELINES = ("brainnetcnn","bnt","braingnn")
DEADLINE = 1795492800  # 2026-11-24 12:00 UTC+8 (verified below at launch)
HANDOFF = FC/"handoff/mv_winner_seed11.json"

def read(path):
    return json.loads(path.read_text())

def dump(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")
    os.replace(f.name,path)

def name(task,method,seed,round_no):
    return f"t30-r{round_no}-{task}-{method}-s{seed}"
