"""Relay the seven missing approved SDSU MRI pairs to the school private BIDS mirror."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

BASE=Path("/data2/project-user/neurostorm_2d/fc_foundation")
DATA=BASE/"abide2_fmriprep_admission/oom30/private/raw-mirror"
PREFIX="data/Projects/ABIDE2/RawData/ABIDEII-SDSU_1/"
ROOT=DATA/"ABIDEII-SDSU_1"
PLAN=DATA/"plan.json"
ENTRY="cd /data2/project-user/neurostorm_2d/fc_foundation/abide2_fmriprep_admission/oom30 && python3 sdsu_transfer.py "


def plan():
    if PLAN.exists():return json.loads(PLAN.read_text())
    catalog=json.loads((BASE/"task6/private/public-keys-base-1201.json").read_text())["sdsu1"]
    site=json.loads((BASE/"task6/split-bni-emc/abide2-site.json").read_text())
    allowed=set(json.loads((BASE/"task6/split-2216/Clean.json").read_text())["people"])
    local=json.loads((DATA.parent/"design-extra.json").read_text())
    members=sorted("sub-"+k.split("/")[1] for k in allowed if site.get(k)=="SDSU_1" and "sub-"+k.split("/")[1] not in local)
    assert len(members)==7
    keys=set()
    for person in members:
        raw=[k for k in catalog if k.startswith(PREFIX+person+"/")]
        bold=sorted(k for k in raw if "/func/" in k and k.endswith("_bold.nii.gz") and "task-rest" in k)[0]
        anatdir=bold.split("/func/")[0]+"/anat/"
        t1=sorted(k for k in raw if k.startswith(anatdir) and k.endswith("_T1w.nii.gz"))[0]
        keys.update((bold,t1))
        keys.add(bold[:-7]+".json" if bold[:-7]+".json" in raw else PREFIX+"task-rest_bold.json")
        if t1[:-7]+".json" in raw:keys.add(t1[:-7]+".json")
    assert all(k in catalog and k.startswith(PREFIX) for k in keys)
    DATA.mkdir(parents=True,exist_ok=True)
    p=PLAN.with_suffix(".tmp");p.write_text(json.dumps(sorted(keys)));p.replace(PLAN)
    return sorted(keys)


def receive(idx,etag,size):
    key=plan()[idx]
    target=ROOT/key[len(PREFIX):]
    assert target.resolve().is_relative_to(ROOT)
    target.parent.mkdir(parents=True,exist_ok=True)
    receipt=target.with_name(target.name+".verified")
    if receipt.exists() and target.stat().st_size==size:
        r=json.loads(receipt.read_text());assert r["etag"]==etag
        print("complete",flush=True);return
    print("ready",flush=True)
    digest=hashlib.sha256();md5=hashlib.md5()
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as out:
        tmp=Path(out.name)
        try:
            for block in iter(lambda:sys.stdin.buffer.read(1024*1024),b""):
                out.write(block);digest.update(block);md5.update(block)
            out.flush()
            if tmp.stat().st_size!=size or ("-" not in etag and md5.hexdigest()!=etag):raise ValueError("object verification failed")
            tmp.replace(target)
        finally:
            if tmp.exists():tmp.unlink()
    tmp=receipt.with_suffix(".part");tmp.write_text(json.dumps(dict(sha256=digest.hexdigest(),etag=etag,bytes=size)));tmp.replace(receipt)
    print(digest.hexdigest(),flush=True)


def relay(ssh):
    keys=json.loads(subprocess.check_output(ssh+[ENTRY+"plan"]))
    def one(pair):
        i,key=pair
        url="https://fcp-indi.s3.amazonaws.com/"+urllib.parse.quote(key)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=60) as response:
                    etag=response.headers["ETag"].strip('"')
                    assert all(s in "0123456789abcdef-" for s in etag)
                    size=int(response.headers["Content-Length"])
                    with subprocess.Popen(ssh+[ENTRY+f"receive {i} {etag} {size}"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
                        if proc.stdout.readline().strip()==b"complete":return
                        digest=hashlib.sha256()
                        for block in iter(lambda:response.read(1024*1024),b""):
                            proc.stdin.write(block);digest.update(block)
                        proc.stdin.close()
                        if proc.stdout.readline().strip()!=digest.hexdigest().encode() or proc.wait()!=0:raise IOError("relay hash mismatch")
                return
            except (OSError,ValueError):
                if attempt==2:raise
    with concurrent.futures.ThreadPoolExecutor(2) as workers:list(workers.map(one,enumerate(keys)))
    subprocess.run(ssh+[ENTRY+"finish"],check=True)


if __name__=="__main__":
    os.umask(0o077)
    mode=sys.argv[1]
    if mode=="relay":relay(["ssh",*sys.argv[2:]])
    elif mode=="plan":print(json.dumps(plan()))
    elif mode=="receive":receive(int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
    elif mode=="finish":
        assert all((ROOT/k[len(PREFIX):]).with_name(Path(k).name+".verified").exists() for k in plan())
        (DATA/"all-verified").touch()
        os.environ["OPENBLAS_NUM_THREADS"]="1"
        result=subprocess.run(["/usr/bin/python3",str(Path(__file__).with_name("design_pool.py")),"--inventory"],check=True,
                              env=dict(os.environ,PYTHONPATH=str(BASE/"hcp_wm_behavior_20261114/null_cpu/site")))
