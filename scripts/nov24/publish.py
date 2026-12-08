"""Publish completed server aggregates from a dedicated, authenticated checkout."""
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

repo=Path(sys.argv[1]).resolve()
transport=os.environ["NOV24_TRANSPORT"]
remote="/root/autodl-tmp/fc/runs/nov24/packages"
tasks=("asd","adhd","sz_cobre","sz_ucla","sz_pooled")
titles={"B1":"概念空间与同侧置换","B2":"各尺度扰动","B3":"脑区与网络读出","B4":"跨图谱分类","B5":"检查点轮次"}

def git(*args,check=True):
    return subprocess.run(["git","-C",str(repo),*args],capture_output=True,text=True,check=check)

def expected(stage):
    if stage=="B1":return {f"{t}_{s}" for t in tasks for s in ("concepts.tsv","concepts.png")}
    if stage=="B2":return {"B2_probe.tsv","B2_reconstruction.tsv","B2_summary.png"}
    if stage=="B3":return {f"{t}_{s}" for t in tasks for s in ("ROI.tsv","networks.tsv","ROI_V4_S2.png","ROI_raw.png")}
    if stage=="B4":return {f"B4_{t}.tsv" for t in tasks if t!="adhd"}|{f"B4_{t}_paired.tsv" for t in tasks if t!="adhd"}|{"B4_summary.png"}
    return {"B5_probe.tsv","B5_summary.png"}

def validate_table(name,content):
    r=csv.DictReader(io.StringIO(content.decode()),delimiter="\t")
    allowed=set("task model seed low high rank concept p q epoch arm scale endpoint roi cell network training test n estimate contrast".split())
    assert set(r.fieldnames)<=allowed and "estimate" in r.fieldnames,name
    assert len(list(r))>0,name

def publish(stage):
    target=repo/"reports/nov24_readouts"/stage
    marker=target/"complete.md"
    if marker.is_file():return True
    response=subprocess.run([transport,f"test -f {remote}/{stage}.tgz && cat {remote}/{stage}.tgz"],capture_output=True,timeout=90)
    if response.returncode:return False
    with tarfile.open(fileobj=io.BytesIO(response.stdout),mode="r:gz") as ar:
        assert set(ar.getnames())==expected(stage) and len(ar.getnames())==len(expected(stage))
        data={}
        for item in ar.getmembers():
            assert item.isfile() and item.size<12000000
            raw=ar.extractfile(item).read()
            if item.name.endswith(".tsv"):validate_table(item.name,raw)
            else:assert raw.startswith(b"\x89PNG\r\n\x1a\n")
            data[item.name]=raw
    target.mkdir(exist_ok=True,parents=True)
    for name,raw in data.items():(target/name).write_bytes(raw)
    lines=["# "+stage+" · "+titles[stage],"","沿用[评分协议](../README.md)。所有数值为冻结名单的聚合结果。",""]
    if stage=="B1":
        lines+=["每队列 200 次同侧置换、59 个概念一起做 BH 校正。下表列出观察 AUROC 最高的概念和该队列通过 q ≤ 0.05 的总数。","", "|队列|最高概念|AUROC|经验 p|BH q|通过校正数|","|---|---|---:|---:|---:|---:|"]
        for t in tasks:
            rr=list(csv.DictReader(io.StringIO(data[t+"_concepts.tsv"].decode()),delimiter="\t"));r=rr[0]
            lines.append(f"| {t} | {r['concept']} | {float(r['estimate']):.3f} | {float(r['p']):.4f} | {float(r['q']):.4f} | {sum(float(x['q'])<=.05 for x in rr)} |")
        lines+=["","[概念投影与 FC 患者减对照](README.md)",""]
    lines += [f"- [{name}]({name})" for name in sorted(data)]
    marker.write_text("\n".join(lines)+"\n")
    status=repo/"docs/status.md"
    with status.open("a") as f:f.write(f"\n11 月 24 日 CPU 读出 {stage} 完成。[{titles[stage]}聚合表和图](../reports/nov24_readouts/{stage}/complete.md)\n")
    git("add",str(target.relative_to(repo)),"docs/status.md")
    git("commit","-m",f"Publish completed {stage} frozen readout tables and figures")
    return True

def sync():
    # This checkout is exclusively owned by the publisher.
    result=git("pull","--rebase","origin","main",check=False)
    if result.returncode:
        if git("diff","--name-only","--diff-filter=U").stdout.strip()!="docs/status.md":
            raise RuntimeError(result.stderr)
        local=git("show","REBASE_HEAD","--format=","--unified=0","--","docs/status.md").stdout
        add=[l[1:] for l in local.splitlines() if l.startswith("+11 月 24 日 CPU 读出 ")]
        assert len(add)==1
        git("checkout","--ours","docs/status.md")
        with (repo/"docs/status.md").open("a") as f:f.write("\n"+add[0]+"\n")
        git("add","docs/status.md");git("-c","core.editor=true","rebase","--continue")
    if git("rev-list","--count","origin/main..HEAD").stdout.strip()!="0":git("push","origin","HEAD:main")

if __name__=="__main__":
    while True:
        try:
            sync()
            for stage in titles:
                if publish(stage):sync()
            if all((repo/f"reports/nov24_readouts/{s}/complete.md").is_file() for s in titles):break
        except Exception as err:print(time.ctime(),repr(err),flush=True)
        time.sleep(300)
