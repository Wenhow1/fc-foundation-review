"""Publish labeled downstream tables alongside the original task 37 checksum bundle."""
import csv
import sys
from pathlib import Path

def publish(folder):
    out=folder/"seen_pairs"
    out.mkdir(exist_ok=True)
    for name in ("retrieval","metrics","distance_bins","transfer_paired","fusion_paired","transfer_two_references"):
        with (folder/(name+".tsv")).open() as src,(out/(name+".tsv")).open("w") as dest:
            rows=csv.DictReader(src,delimiter="\t")
            writer=csv.DictWriter(dest,fieldnames=[*rows.fieldnames,"interpretation"],delimiter="\t")
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row,interpretation="见过配对（队列含训练者），仅描述"))
    (folder/"interpretation.md").write_text(
        "下游队列的认人、表示几何、距离分布、跨图谱迁移和融合结果均标为“见过配对（队列含训练者）”，仅作描述。"
        "逐任务训练足迹见 pair_exposure.tsv，带口径的结果表在 seen_pairs/。"
        "任务 39 的主要跨图谱诊断见本臂 heldout_retrieval.json 和 heldout_vs_X0.json。"
        "五个冻结分类探针计入原有 AUROC 判据。\n")

if __name__=="__main__":
    publish(Path(sys.argv[1]))
