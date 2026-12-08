"""Copy and check only public aggregate files on the publishing machine."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path

SERVER="/root/autodl-tmp/fc/runs/task37/reports/downstream_atlas_fusion"
MODELS=("11","12","13","mean_11_12_13")
FILES=("verification.json","metrics.tsv","paired.tsv")

def collect(remote,folder):
    def fetch(name):
        return subprocess.check_output([remote,f"cat {SERVER}/{name}"],timeout=45)
    assert json.loads(fetch("status.json"))["state"]=="complete"
    data={n:fetch(n) for n in FILES}
    verification=json.loads(data["verification.json"])
    assert verification["outer_fold_files"]==100 and verification["bootstrap_seed"]==24
    for n in ("metrics.tsv","paired.tsv","design.json","smoke.json"):
        content=data[n] if n in data else (folder/n).read_bytes()
        assert hashlib.sha256(content).hexdigest()==verification["sha256"][n]
    tasks=json.loads((folder/"design.json").read_text())["tasks"]
    for paired in (False,True):
        name="paired.tsv" if paired else "metrics.tsv"
        rows=list(csv.DictReader(io.StringIO(data[name].decode()),delimiter="\t"))
        keys=["task","model","readout"]+(["reference_model","reference_readout"] if paired else [])
        expected=set()
        for task,info in tasks.items():
            for arm in MODELS:
                for fusion in ("concat","prob_mean"):
                    if paired:
                        expected.update([(task,arm,fusion,arm,info["reference"]),(task,arm,fusion,"raw",fusion)])
            if not paired:
                expected.update((task,arm,r) for arm in ("raw",*MODELS) for r in (*info["atlases"],"concat","prob_mean"))
        assert {tuple(row[k] for k in keys) for row in rows}==expected
        assert len(rows)==len(expected)==(80 if paired else 105)
        for row in rows:
            fields={"n","valid_draws",*keys}
            for m in ("AUROC","balanced_accuracy"):
                names=[m,m+"_low",m+"_high"]
                fields.update(names)
                point,lo,hi=map(float,(row[n] for n in names))
                bound=-1 if paired else 0
                assert bound<=point<=1 and bound<=lo<=hi<=1
            assert set(row)==fields and int(row["n"])==tasks[row["task"]]["n"]
            assert int(row["valid_draws"])==verification["draws"]==2000
    for n,content in data.items():
        (folder/n).write_bytes(content)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote",help="SSH command wrapper accepting one server command")
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    collect(args.remote,args.folder)
