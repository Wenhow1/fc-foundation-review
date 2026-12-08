"""Verify and export only aggregate task-37 supplement tables and seven histogram PNGs."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

SERVER="/root/autodl-tmp/fc/runs/task37/supplement/reports"
PAIRS={"asd":[("AAL116","CC200")],"adhd":[("Power264","AAL116sphere"),("Power264","CC200sphere"),("AAL116sphere","CC200sphere")],
       **{t:[("Power264","AAL116sphere")] for t in ("sz_cobre","sz_ucla","sz_pooled")}}
TABLES={"retrieval":70,"metrics":255,"transfer_paired":70,"fusion_paired":185,"distance_bins":1050}

def collect(wrapper,folder):
    def fetch(name):
        return subprocess.check_output([wrapper,f"cat {SERVER}/{name}"],timeout=60)
    assert json.loads(fetch("status.json"))["state"]=="complete"
    receipt=fetch("verification.json")
    info=json.loads(receipt)
    files={n+".tsv" for n in TABLES}|{"coverage.json"}
    files|={f"hist_{t}_{a}_{b}.png" for t,pairs in PAIRS.items() for a,b in pairs}
    assert set(info["sha256"])==files and info["fold_files"]==100 and info["histograms"]==7
    assert set(info["models"])=={"raw","11","12","13"}
    data={}
    for n,h in info["sha256"].items():
        payload=fetch(n)
        assert hashlib.sha256(payload).hexdigest()==h
        if n.endswith(".tsv"):
            rows=list(csv.DictReader(io.StringIO(payload.decode()),delimiter="\t"))
            assert len(rows)==TABLES[n[:-4]] and {r["task"] for r in rows}==set(PAIRS)
            assert {r["model"] for r in rows}=={"raw","11","12","13","seed_mean"}
            assert not set(rows[0]).intersection({"key","keys","person","subject","id","scan"})
            if "valid_draws" in rows[0]:
                assert all(int(r["valid_draws"])==2000 for r in rows)
        elif n.endswith(".png"):
            assert payload.startswith(b"\x89PNG\r\n\x1a\n")
        data[n]=payload
    for n,blob in dict(data,**{"verification.json":receipt}).items():
        (folder/n).write_bytes(blob)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("wrapper");p.add_argument("folder",type=Path)
    a=p.parse_args();collect(a.wrapper,a.folder)
