"""Write an evidence-based, fail-closed diagnosis using development validation and final reference results."""
import json
import shutil
from pathlib import Path
import numpy as np
from common import BASELINES,OUTPUT,RUN,read,dump

D=RUN/"repair/diagnosis"

def publish_curves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=OUTPUT/"repair"
    dest.mkdir(parents=True,exist_ok=True)
    for p in sorted(D.glob("*.curve.json")):
        data=[v for v in read(p) if "train" in v and "validation" in v]
        shutil.copyfile(p,dest/p.name)
        if not data:
            continue
        axis="epoch" if "epoch" in data[0] else "step"
        fig,axs=plt.subplots(1,2,figsize=(8,3),layout="constrained")
        for ax,metric in zip(axs,("auc","loss")):
            for group in ("train","validation"):
                ax.plot([v[axis] for v in data],[v[group][metric] for v in data],label=group)
            ax.set(xlabel=axis,ylabel=metric.upper())
            ax.legend()
        fig.suptitle(p.name.removesuffix(".curve.json"))
        fig.savefig(dest/(p.name.removesuffix(".curve.json")+".png"),dpi=140)
        plt.close(fig)
    for f in ("report.md","decision.json","cc200_preparation.json","first_round_audit.json"):
        if (D/f).exists():
            shutil.copyfile(D/f,dest/f)

def decide():
    if (D/"decision.json").exists():
        return read(D/"decision.json")
    rows=[D/f"bnt-author-{i}.json" for i in range(5)]
    controls=[D/f"{m}-horizon-0.json" for m in BASELINES]
    results={}
    failed=(D/"gpu_stop.json").exists() or (D/"gpu_failed.json").exists()
    if not failed and not all(p.exists() for p in rows+controls):
        return None
    if not ((D/"ann_author.json").exists() or (D/"ann_failed.json").exists()):
        return None
    native=read(D/"ann_author.json") if (D/"ann_author.json").exists() else read(D/"ann_failed.json")
    rescue=None
    if native.get("state")=="diverged":
        if not ((D/"ann_lower_lr.json").exists() or (D/"ann_lower_failed.json").exists()):
            return None
        rescue=read(D/"ann_lower_lr.json") if (D/"ann_lower_lr.json").exists() else read(D/"ann_lower_failed.json")
        results["ann4brains_lr_sensitivity"]=rescue
    results["ann4brains"]=native
    trials=[read(p) for p in rows if p.exists()]
    if trials:
        results["bnt_reference"]=dict(repeats=len(trials),mean_auc=float(np.mean([r["final_test"]["auc"] for r in trials])),
                                      sd_auc=float(np.std([r["final_test"]["auc"] for r in trials])))
    # A short-training explanation requires persistent improvement over the early window on
    # validation as well as training, for each architecture. Do not tune on the diagnostic test.
    conditions=[]
    for p in controls:
        if p.exists():
            r=read(p)
            ok=r["val_gain"]>=.03 and r["loss_drop"]>0
            results[r["method"]]=dict(late_minus_early_validation_auc=r["val_gain"],train_loss_drop=r["loss_drop"],
                                      final_train=r["final_train"],final_validation=r["final_val"],supported=ok)
            conditions.append(ok)
    allow=not failed and len(trials)==5 and ("final_test" in native or (rescue and "final_test" in rescue)) and len(conditions)==3 and all(conditions)
    result=dict(state="verified_training_horizon" if allow else "unresolved_baselines_quarantined",
                curves_directory=str(D),evidence=results)
    allow=bool(allow)
    if allow:
        dump(D/"cleared.json",result)
    dump(OUTPUT/"baseline_diagnosis.json",result)
    lines=["# ABIDE-I CC200 基线排查结果","",
           "已用学校端按人核对的 PCP 时序重算作者流程输入，并与项目签名 FC 和两份表型记录逐人对照。正确率、分数离散度、训练与验证损失及 AUROC 见同目录逐轮曲线。"]
    lines[2]=lines[2].replace("正确率、","")
    if trials:
        lines+=["",f"BNT 作者默认训练完成 {len(trials)} 次，最终开发测试 AUROC 的算术平均为 {results['bnt_reference']['mean_auc']:.3f}，原文为 0.802。"]
    lines+=["",f"BrainNetCNN 原作者 Caffe 复现：{native.get('final_test',native.get('state'))}。","",
            "| 模型 | 第 26–30 轮减第 4–6 轮验证 AUROC | 训练损失下降 | 最终训练 / 验证 AUROC |","|---|---:|---:|---:|"]
    for m in BASELINES:
        if m in results:
            a=results[m]
            lines.append(f"| {m} | {a['late_minus_early_validation_auc']:+.3f} | {a['train_loss_drop']:+.3f} | {a['final_train']['auc']:.3f} / {a['final_validation']['auc']:.3f} |")
    lines+=["","已安排三种修复基线复跑。" if allow else "三种基线暂缓进入主表。当前结果没有共同确认训练过短能解释三种模型的异常。"]
    (D/"report.md").write_text("\n".join(lines)+"\n")
    if rescue:
        with (D/"report.md").open("a") as f:
            f.write("\nCaffe 默认学习率的首次非有限输出检查点为第 "+str(native.get("iterations"))+" 步。仅将学习率降至 0.0001 的对照结果为 "+str(rescue.get("final_test",rescue.get("state")))+"。\n")
    publish_curves()
    dump(D/"decision.json",result)
    shutil.copyfile(D/"decision.json",OUTPUT/"repair/decision.json")
    return result
