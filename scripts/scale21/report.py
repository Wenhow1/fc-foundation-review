"""Render aggregate-only launch/final records; no participant or model artifacts are opened."""
import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
import shutil

ORDER=("C0","C3","C2","C5","C1","C4")
ARMS=tuple(sorted(ORDER))


def get(root,name):
    return json.loads((root/name).read_text())


def tsv(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows({k:"NA" if v is None else v for k,v in r.items()} for r in rows)


def launch(agg,out):
    q=get(agg,"queue.json")
    timeline=q["timeline"]
    starts=[x for x in timeline if x["event"]=="train_start"]
    assert starts and q["phase"] in ("train","complete")
    origin=dt.datetime.fromisoformat(starts[0]["time"])
    capacity=32607-768
    budgets=q["reserve_MiB"]
    # FIFO capacity simulation using measured formal-update throughput. All jobs already did 200 updates.
    ended={};now=0.;active={};rows=[]
    for a in ORDER:
        p=get(agg,a+"_pilot.json")
        while sum(budgets[k] for k in active)+budgets[a]>capacity:
            now=min(active.values());active={k:v for k,v in active.items() if v>now}
        secs=p["seconds"]/200*(41130-200)*1.08
        ended[a]=now+secs;active[a]=ended[a]
        eta=origin+dt.timedelta(seconds=ended[a])
        rows.append(dict(arm=a,host=p["host"],parameters=p["parameters"],steps=p["steps"],
            seconds=p["seconds"],people_per_second=200/p["seconds"],process_MiB=p["process_MiB"],
            reserved_MiB=p["peak_reserved_MiB"],proc_sm_percent=p["process_sm_percent"],
            sm_samples=p["sm_samples"],device_util_percent=p["device_util_percent"],
            train_minutes_per_epoch=p["projected_train_min"],projected_start=(origin+dt.timedelta(seconds=now)).isoformat(),
            projected_end=eta.isoformat()))
    tsv(out/"launch.tsv",rows)
    params=[]
    for a in ARMS:
        z=get(agg,a+"_params.json");assert sum(z["components"].values())==z["total"]
        params.extend(dict(arm=a,component=k,parameters=v,total=z["total"]) for k,v in z["components"].items())
    tsv(out/"parameters.tsv",params)
    lines=["# 任务 21 · AutoDL 启动实测","",
           "前 200 步均属于正式轨迹；六组共用同一人员顺序。轮时为训练段折算，完成时间按固定优先级、显存预留、实测吞吐及 8% 评估／保存预算推算。共享计算资源会随同时运行的组数变化，排队时间和完成时刻为估计。","",
           "|配置|训练机|总参数|进程显存 MiB|200 步秒|分钟／训练轮|进程 SM 利用率|整卡利用率|预计第 10 轮完成（UTC+8）|",
           "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        proc=r['proc_sm_percent'];gpu=r['device_util_percent']
        lines.append(f"|{r['arm']}|AutoDL|{r['parameters']:,}|{r['process_MiB']}|{r['seconds']:.1f}|{r['train_minutes_per_epoch']:.1f}|{proc:.1f}%|{gpu:.1f}%|{r['projected_end'][:16].replace('T',' ')}|" if proc is not None and gpu is not None else
                     f"|{r['arm']}|AutoDL|{r['parameters']:,}|{r['process_MiB']}|{r['seconds']:.1f}|{r['train_minutes_per_epoch']:.1f}|采样缺失|{gpu}|{r['projected_end'][:16]}|")
    lines+=["","显存为工程与正式测试分开测量；本表列正式 200 步期间的进程读数。SM 利用率来自 nvidia-smi pmon 的本进程有效样本；整卡指标包含同卡其他初筛组。初筛中每个训练进程限制 CPU 线程。各组完成后，学校端按 SHA-256 验证最终轮与 best 的副本。[参数分项](parameters.tsv) · [预登记](../../docs/scale_sweep_v1.md)",""]
    (out/"launch.md").write_text("\n".join(lines))


def final(agg,out,backup):
    f=get(agg,"final.json");b=json.loads(backup.read_text());assert set(b)==set(ARMS)
    params=[];epochs=[];cells=[];attn=[]
    for a in ARMS:
        z=get(agg,a+"_epochs.json");h=z["history"];assert len(h)==10
        assert [v['epoch'] for v in h]==list(range(1,11))
        assert sorted(b[a]["files"])==["best.pt","epoch_010.pt"]
        for v in h:
            ep=v["epoch"];e=v["hcp"]["E"]
            assert v["updates"]==ep*4113
            epochs.append(dict(arm=a,epoch=ep,updates=v["updates"],REST1=e[0],REST2=e[1],
                train_seconds=v["train_seconds"],epoch_seconds=v["epoch_seconds"],reserved_peak_MiB=v["reserved_peak_MiB"]))
            layers=v["hcp"]["attention_entropy_and_p95"]
            assert len(layers)==z["config"]["layers"]
            attn.extend(dict(arm=a,epoch=ep,layer=i+1,normalized_entropy=d[0],single95_fraction=d[1]) for i,d in enumerate(layers))
            if ep in (5,10):
                assert sum(k.startswith("cell/") for k in v["v21"])==26
                for k,r in sorted(v["v21"].items()):cells.append(dict(arm=a,epoch=ep,scope=k,**r))
            else:assert v['v21'] is None
        below=[r['epoch'] for r in h if r['hcp']['E'][1]<21.76]
        drops=[y['epoch'] for x,y in zip(h,h[1:]) if x['hcp']['E'][1]-y['hcp']['E'][1]>5]
        for key,values in [('below_PCA',below),('drop_gt5',drops)]:
            assert (key in z['flags'])==bool(values)
            if values:assert z['flags'][key]['epoch']==values[0]
    tsv(out/'epochs.tsv',epochs);tsv(out/'validation.tsv',cells);tsv(out/'attention.tsv',attn)
    ranking=sorted(ARMS,key=lambda a:(-f['arms'][a]['REST2'],a))
    eligible=[a for a in ranking if a!='C0' and not f['arms'][a]['abnormal']][:2]
    assert eligible==f['selected'] and ranking==f['ranking']
    shutil.copyfile(agg/'final.json',out/'final.json')
    shutil.copyfile(backup,out/'school_backups.json')
    lines=["# 任务 21 · 第 10 轮初筛结果","",f"全部六组完成。符合确认准入条件：{', '.join(eligible) if eligible else '无'}。下一阶段如采用宽度 512，按 C5 与 C3 第 10 轮 REST2 的比较，学习率为 {f['W512_confirmation_lr']:.5f}。确认训练未启动。","",
           "|排名|配置|参数量|REST1（%）|REST2（%）|首次触发的异常类型与轮次|","|---:|---|---:|---:|---:|---|"]
    for i,a in enumerate(ranking,1):
        r=f['arms'][a];flags=', '.join(f"{k}（第{v['epoch']}轮）" for k,v in r['flags'].items())
        lines.append(f"|{i}|{a}|{r['parameters']:,}|{r['REST1']:.3f}|{r['REST2']:.3f}|{flags or '无'}|")
    lines+=['','72 人开发集的固定 PCA REST2 为 21.76%。异常判定覆盖第 1–10 轮；排名使用未舍入值。','',
            '|配置|第10轮 HCP E（%）|非HCP E（%）|非HCP PCA可用子集 模型 / PCA（%）|','|---|---:|---:|---:|']
    for a in ranking:
        g=get(agg,a+'_epochs.json')['history'][-1]['v21'];p=g['PCA-eligible/non-HCP']
        lines.append(f"|{a}|{g['group/HCP']['E']:.3f}|{g['group/non-HCP']['E']:.3f}|{p['E']:.3f} / {p['PCA_E']:.3f}|")
    lines+=['','第 5、10 轮的 26 格和 HCP／非 HCP 人级汇总、PCA 同范围对照见[验证表](validation.tsv)。[逐轮终点](epochs.tsv) · [各层注意力](attention.tsv) · [参数量](parameters.tsv) · [学校备份哈希](school_backups.json)。','']
    (out/'final.md').write_text('\n'.join(lines))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['launch','final']);p.add_argument('aggregate',type=Path);p.add_argument('output',type=Path);p.add_argument('--backup',type=Path)
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    if args.stage=='launch':launch(args.aggregate,args.output)
    else:final(args.aggregate,args.output,args.backup)
