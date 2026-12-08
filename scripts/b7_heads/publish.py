"""Deliver the completed server report into a dedicated clean sparse checkout."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

checkout=Path(sys.argv[1])
transport=sys.argv[2]
base="reports/nov24_readouts/B7"
server="/root/autodl-tmp/fc/runs/b7_heads"
counts={"main.tsv":50,"secondary.tsv":50,"paired.tsv":110,"raw_nonlinear_vs_V4_H1.tsv":15,"flags.tsv":12}
allowed={"task","n","feature","head","reference_feature","reference_head","mean_AUROC_delta","positive_lower_bounds","flag"}
allowed.update(m+s for m in ("AUROC","ACC","sensitivity","specificity") for s in ("","_lo","_hi"))
statusline="B7 换分类头附录完成。恒定 V4 和 S2 各 50 行，110 行配对及 15 行原始 FC 非线性头对主表 V4 H1 的直接比较见[汇总](../reports/nov24_readouts/B7/results.md)。"

def git(*a,check=True):
    return subprocess.run(["git","-C",str(checkout),*a],check=check,capture_output=True,text=True)

def publish():
    local=checkout/base
    pull=git("pull","--rebase","origin","main",check=False)
    if pull.returncode:
        conflict=git("diff","--name-only","--diff-filter=U").stdout.strip()
        if conflict!="docs/status.md":raise RuntimeError(pull.stderr)
        git("checkout","--ours","docs/status.md")
        with (checkout/"docs/status.md").open("a") as f:f.write("\n"+statusline+"\n")
        git("add","docs/status.md");git("-c","core.editor=true","rebase","--continue")
    if not (local/"results.md").is_file():
        cmd=f'cd {server}; test -f reports/verification.json && cd reports && tar czf - '+" ".join([*counts,"results.md","verification.json"])
        r=subprocess.run([transport,cmd],capture_output=True,timeout=90)
        if r.returncode:return False
        with tarfile.open(fileobj=io.BytesIO(r.stdout),mode="r:gz") as af:
            assert {n.name for n in af.getmembers()}==set(counts)|{"results.md","verification.json"}
            assert all(m.isfile() and m.size<2000000 for m in af.getmembers())
            payload={m.name:af.extractfile(m).read() for m in af.getmembers()}
        audit=json.loads(payload["verification.json"])
        assert audit["rows"]==counts and audit["bootstrap"]==2000 and audit["frozen_folds"]==25
        for name in set(payload)-{"verification.json"}:
            assert hashlib.sha256(payload[name]).hexdigest()==audit["sha256"][name]
            if name in counts:
                r=csv.DictReader(io.StringIO(payload[name].decode()),delimiter="\t")
                assert set(r.fieldnames)<=allowed and len(list(r))==counts[name]
        for name,body in payload.items():(local/name).write_bytes(body)
        with (checkout/"docs/status.md").open("a") as f:f.write("\n"+statusline+"\n")
        git("add",base,"docs/status.md");git("commit","-m","Publish B7 paired classifier-head comparisons and verified five-cohort metrics")
    git("push","origin","HEAD:main")
    sha=git("log","-1","--format=%H","--",base+"/results.md").stdout.strip()
    git("fetch","origin","main");git("merge-base","--is-ancestor",sha,"origin/main")
    (checkout.parent/"published.txt").write_text(sha+"\n")
    print("B7 published",sha,flush=True)
    if sys.platform=="darwin":
        subprocess.run(["/usr/bin/osascript","-e",f'display notification "五队列结果已推 main，提交 {sha[:10]}" with title "B7 分类头对照完成"'],check=False)
    return True

if __name__=="__main__":
    while True:
        try:
            if publish():break
        except Exception as e:print(time.ctime(),repr(e),flush=True)
        time.sleep(300)
