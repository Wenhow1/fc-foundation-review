"""Descriptive QC of the published matrices and deterministic briefing figures."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from maps import OUT, digest, save_json
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from public_inputs import REP
from scipy.stats import pearsonr, spearmanr

CJK = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if CJK.exists():
    font_manager.fontManager.addfont(str(CJK))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(CJK)).get_name()
plt.rcParams["axes.unicode_minus"] = False
INK = "#172f43"
TEAL = "#00766b"


def run(ref):
    terms = pd.read_csv(OUT / "terms.tsv", sep="\t")
    wm = terms.loc[terms["query"] == "working memory", "term_id"].item()
    index = json.loads((OUT / "index.json").read_text())
    alefile = Path("reports/wm_maps_subcortical/Glasser379.tsv")
    ale = pd.read_csv(alefile, sep="\t")
    with np.load(OUT / index["HCP-YA/Glasser379"]["file"]) as z:
        np.testing.assert_array_equal(z["labels"], ale.ROI)
        np.testing.assert_array_equal(ale.row, np.arange(1, 380))
        raw, weight = z["raw"][wm], z["positive_l1"][wm]
    qc = {}
    for label, x, y in [
        ("positive_L1_vs_ALE_W", weight, ale.W),
        ("signed_mean_vs_mean_ALE", raw, ale.mean_ALE),
    ]:
        qc[label] = {
            "n": len(x),
            "pearson_r": float(pearsonr(x, y).statistic),
            "spearman_rho": float(spearmanr(x, y).statistic),
        }
    save_json(
        dict(reference=str(alefile), reference_sha256=digest(alefile), **qc),
        OUT / "ale_check.json",
    )
    r = qc["positive_L1_vs_ALE_W"]["pearson_r"]
    df = pd.DataFrame(
        {
            "row": ale.row,
            "ROI": ale.ROI,
            "neuroquery_raw": raw,
            "neuroquery_W": weight,
            "ale_W": ale.W,
            "mean_ALE": ale.mean_ALE,
        }
    )
    df.to_csv(OUT / "working_memory_glasser379.tsv", sep="\t", index=False)
    ns = pd.read_csv(OUT / "neurosynth_comparison.tsv", sep="\t").set_index("term")
    with np.load(OUT / index["HCP-YA/Glasser379"]["file"]) as z:
        for i, t in enumerate(z["control_terms"]):
            j = terms.loc[terms["query"] == t, "term_id"].iloc[0]
            for name in ("raw", "positive_l1"):
                x, y = z[name][j], z["control_" + name][i]
                ns.loc[t, "glasser379_r_" + name] = (
                    pearsonr(x, y).statistic if np.ptp(x) and np.ptp(y) else np.nan
                )
    ns.to_csv(OUT / "neurosynth_comparison.tsv", sep="\t", na_rep="NA")
    img = nib.as_closest_canonical(nib.load(ref / "aal.nii.gz"))
    labels = np.asarray(img.dataobj).squeeze().astype(int)
    ledger = pd.read_csv("configs/coordinates/ABIDE_AAL116.tsv", sep="\t")
    with np.load(OUT / index["ABIDE-I/AAL116"]["file"]) as z:
        np.testing.assert_array_equal(z["labels"], ledger.label)
        vals = np.stack(
            [z["raw"][terms.loc[terms["query"] == t, "term_id"].iloc[0]] for t in REP]
        )
    fig, axes = plt.subplots(4, 2, figsize=(12.0, 11.1))
    fig.subplots_adjust(
        left=0.045, right=0.95, top=0.88, bottom=0.12, wspace=0.10, hspace=0.30
    )
    zcuts = [-14, 6, 32, 52]
    norm = Normalize(-abs(vals).max(), abs(vals).max())
    names = [
        "工作记忆",
        "语言",
        "运动控制",
        "视觉感知",
        "自我参照",
        "孤独症",
        "精神分裂症",
        "阿尔茨海默病",
    ]
    for ax, values, name, term in zip(axes.flat, vals, names, REP):
        lut = np.full(labels.max() + 1, np.nan)
        lut[ledger.label_key] = values
        views = []
        for zmm in zcuts:
            k = round((zmm - img.affine[2, 3]) / img.affine[2, 2])
            plane = lut[labels[:, :, k]].T
            # Crop all cuts to a common extent so hemispheres retain scale.
            views.append(plane)
        ax.imshow(
            np.concatenate(views, axis=1),
            cmap="RdBu_r",
            norm=norm,
            origin="lower",
            interpolation="nearest",
        )
        ax.set_title(f"{name}   ·   {term}", loc="left", fontsize=12.5, color=INK)
        ax.set_axis_off()
    fig.text(
        0.045, 0.955, "词的预测图落在哪些脑区？", fontsize=26, color=INK, weight="bold"
    )
    fig.text(
        0.045,
        0.915,
        "AAL116 各区有符号均值   /   轴位 z = −14、6、32、52 mm   /   图左为解剖左",
        fontsize=13,
        color=INK,
    )
    fig.colorbar(
        ScalarMappable(norm=norm, cmap="RdBu_r"),
        cax=fig.add_axes([0.28, 0.075, 0.44, 0.014]),
        orientation="horizontal",
    )
    fig.text(
        0.5,
        0.024,
        "八个面板共用 NeuroQuery 预测分值色标。白底为图谱外；接近白色的脑区均值接近零。",
        ha="center",
        fontsize=11,
    )
    fig.savefig(OUT / "eight_maps.png", dpi=160, facecolor="white")
    plt.close(fig)
    with np.load(OUT / index["Yeo7_strict"]["file"]) as z:
        net = z["positive_l1"][wm]
    fig = plt.figure(figsize=(13, 7.8), facecolor="#faf9f6")
    fig.text(
        0.057,
        0.91,
        "同一个词，如何连接到不同图谱？",
        fontsize=28,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.058,
        0.85,
        "以工作记忆为例   ·   NeuroQuery 从文献文本预测一张 MNI 脑图",
        fontsize=15,
        color=TEAL,
    )
    fig.text(0.058, 0.73, "按脑区取均值", fontsize=18, color=INK, weight="bold")
    fig.text(
        0.058,
        0.64,
        "把脑图取样到每个 ROI 的实际支持区域。\n皮层表面按面积加权，体积按体素取均值。",
        fontsize=13,
        linespacing=1.65,
    )
    fig.text(0.54, 0.73, "把词连接到公共网络", fontsize=18, color=INK, weight="bold")
    fig.text(
        0.54,
        0.64,
        "直接对网络支持域求均值。每一尺度内截去负值，\n再除以正值之和，得到该词分给各网络的权重。",
        fontsize=13,
        linespacing=1.65,
    )
    ax = fig.add_axes([0.105, 0.20, 0.32, 0.32])
    ax.scatter(
        df.ale_W * 100, df.neuroquery_W * 100, s=12, alpha=0.52, c=TEAL, linewidths=0
    )
    ax.set(xlabel="Sleuth/ALE 权重（%）", ylabel="NeuroQuery 权重（%）")
    ax.set_title(
        f"Glasser379 逐区核对   ·   Pearson r = {r:.3f}", fontsize=12, color=INK
    )
    bx = fig.add_axes([0.565, 0.20, 0.355, 0.32])
    bx.bar(range(7), net * 100, color=TEAL)
    bx.set_xticks(
        range(7),
        ["视觉", "躯体运动", "背侧注意", "腹侧注意", "边缘", "控制", "默认"],
        rotation=25,
    )
    bx.set_ylabel("尺度内权重（%）")
    bx.set_title("工作记忆在 Yeo 7 的权重", fontsize=12, color=INK)
    for panel in [ax, bx]:
        panel.spines[["top", "right"]].set_visible(False)
        panel.tick_params(labelsize=9)
    fig.text(
        0.058,
        0.075,
        "图谱有各自的 ROI 列。知识图谱共享同一套网络节点，词之间另存语义余弦和脑图空间相关。",
        fontsize=13,
        color=INK,
    )
    fig.savefig(OUT / "explainer.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
