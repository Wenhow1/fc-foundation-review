"""Plot measured validation scores for the four one-factor comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser()
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=json.loads(a.report.read_text())
    factors=data["results"]
    fig, axes=plt.subplots(1,4,figsize=(12,3.7),sharey=True)
    titles=["Training mask ratio","Hidden width","GPS layers","Backbone learning rate"]
    for ax,(factor,entries),title in zip(axes,factors.items(),titles):
        for i,entry in enumerate(entries):
            ax.scatter([i-.08,i,i+.08],[100*v for v in entry["per_seed_top1"]],
                       s=24,color="#8ba5c4",zorder=3)
            ax.scatter(i,100*entry["top1"],marker="_",linewidths=2.7,s=330,color="#183b64",zorder=4)
        base=next(e for e in entries if e["value"]==data["config"]["base"][factor])
        ax.axhline(100*base["top1"],color="#89939b",ls="--",lw=.85)
        labels=[f'{100*e["value"]:.0f}%' if factor=="mask_ratio" else str(e["value"]) for e in entries]
        ax.set_xticks(range(len(entries)),labels)
        ax.set_title(title,fontsize=11)
        ax.set_xlim(-.5,2.5)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Cross-scan Top-1 (%)")
    fig.suptitle("Five-atlas mean fusion on 72 HCP-Aging validation participants")
    fig.text(.5,.025,"Dots: three readout seeds   |   Bars: seed mean   |   Dashed line: shared GPU baseline",
             ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.08,1,.94))
    fig.savefig(a.output,dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
