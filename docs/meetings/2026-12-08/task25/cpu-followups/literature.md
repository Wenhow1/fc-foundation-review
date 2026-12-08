# ADHD、UCLA 与图扩散原文核查

## ADHD-200 和 UCLA

| 原文 | 评估口径及核验位置 |
|---|---|
| Li 等，**Attention-Enhanced Temporal and Spatial Feature Extraction Network for ADHD Diagnosis Based on fMRI**，IEEE JBHI 30(9), 7708–7721，2026，DOI 10.1109/JBHI.2026.3668080 | 原文摘要为 ADHD-200 七站、747 人，最高 ACC 76.06% ± 0.65%。逐站表、测试划分和准确率分母未核实。属于老师提及期刊的一条候选，篇名仍待确认。[PubMed](https://pubmed.ncbi.nlm.nih.gov/41740109/) · [Crossref](https://api.crossref.org/works/10.1109/JBHI.2026.3668080) |
| Li 等，**Modeling Functional Brain Networks for ADHD via Spatial Preservation-Based Neural Architecture Search**，IEEE JBHI 28(11), 6854–6864，2024，DOI 10.1109/JBHI.2024.3447010 | 原文摘要确认用 ADHD-200；逐站测试划分与 ACC 未核实。保留为另一条候选。12 月 8 日会议笔记只记到 JBHI 和按站点报告，暂无作者或标题供唯一识别。[PubMed](https://pubmed.ncbi.nlm.nih.gov/39167518/) · [Crossref](https://api.crossref.org/works/10.1109/JBHI.2024.3447010) |
| Zhang 等，**Separated Channel Attention Convolutional Neural Network (SC-CNN-Attention) to Identify ADHD in Multi-Site Rs-fMRI Dataset**，Entropy 22(8), 893，2020，DOI 10.3390/e22080893 | §2、图 3、表 2。五站轮流留一；NYU、Peking、OHSU、KKI、NI 的 ACC 分别 60.4%、65.2%、64.4%、77.7%、75.3%，站均 68.6%。论文五站样本和动态时序模型与本项目划分有差异。[出版原文](https://www.mdpi.com/1099-4300/22/8/893) |
| Quintero López 等，**Multisite Evaluation of BrainNetCNN for ADHD Classification from Static and Dynamic rs-fMRI Functional Connectivity**，Neuropsychologia，2026 年在线，DOI 10.1016/j.neuropsychologia.2026.109601 | 表 1、4、6。NYU 177（90 病例）、Peking 183（74）、NI 39（17）、OHSU 66（28）。站内为按人分层 10 折、重复 5 次，站内 AUC 0.501–0.645；另独立报告 LOSO（含 L2 LR 对照），AUC 0.444–0.639。NYU 参与参考设置开发。论文未发现动态 FC 稳定胜过静态，两个表最适合帮助解释本项目两个协议。[原文 PDF](https://www.sciencedirect.com/science/article/pii/S0028393226002484/pdf) |
| Brown 等，**ADHD-200 Global Competition: diagnosing ADHD using personal characteristic data can outperform resting state fMRI measurements**，Frontiers in Systems Neuroscience 6:69，2012，DOI 10.3389/fnsys.2012.00069 | §3.6、§4。固定原官方留出、三分类，个人信息 LR 62.52%，同留出的影像方案最好 60.51%。标签是健康、ADHD-I、ADHD-C，不能拿两个 ACC 与本项目二分类并列排行。[原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC3460316/) |
| Poldrack 等，**A phenome-wide examination of neural and cognitive function**，Scientific Data 3:160110，2016，DOI 10.1038/sdata.2016.110 | UCLA CNP 数据出处，正式数据描述为 HC 130、SZ 50、BD 49、ADHD 43。本文提供样本定义，无分类成绩。本项目 QC 后开发二分类是 50 SZ、121 NC，共 171 人。[正式数据说明](https://doi.org/10.1038/sdata.2016.110) · [数据集](https://openneuro.org/datasets/ds000030) |
| Gengeç Benli 等，**Comparative Evaluation of Resting-State fMRI Representations for Schizophrenia Classification Using Deep Learning**，Alpha Psychiatry 27(5)，2026，DOI 10.31083/AP53200 | §2.1、2.6、3.1。QC 后 UCLA 44 SZ/112 HC，合并 COBRE 后共 236（78 SZ/158 HC），按诊断分层五折，无站点分层。ALFF + ResNet-50 的平均 ACC/AUC/F1 是 80.10%/75.95%/86.06%，是合并五折的成绩。另一个方法学参照 DCL 用 CNP 多模态 sMRI+fMRI、十折，属不同输入和疾病对比。[Alpha Psychiatry 原文](https://journal.hep.com.cn/AP/EN/10.31083/AP53200) · [DCL 原文](https://doi.org/10.3389/fnins.2022.832276) |

## 脑图扩散半页笔记

| 方法 | 在什么空间加噪 | 下游到底用了什么 | 证据能支持的比较 |
|---|---|---|---|
| Zhao 等，*Diffusion transformer-augmented fMRI functional connectivity for enhanced autism spectrum disorder diagnosis*，JNE 2025，DOI 10.1088/1741-2552/adb07a | 原始 FC 先经 VQ-VAE，扩散模型在编码后的潜空间中加噪并去噪。低起始噪声用于从真实样本生成扰动近邻。 | 解码成新 FC，作为训练样本增强。用三角边向量训练 MLP。预印本 §4.1 表 1 的同任务 MLP，从无增强 AUC/ACC 0.738/0.667 到 0.765/0.696。 | 支持相对同一 MLP、无增强的收益。已核表中未见同人 TG0-LW + LR 或 Pearson + LR。噪声步 t₀ 用于生成，未用于提取冻结分类特征。[正式元数据](https://pubmed.ncbi.nlm.nih.gov/39883961/) · [可读方法与表](https://arxiv.org/html/2409.18967v1) |
| MAGNET，arXiv:2610.17014，2026 | 归一化 Cholesky 坐标中扰动相关矩阵的表示，去噪时提升为脑区 token，再映回合法相关矩阵。不同于我们的训练折参考点切空间。 | 生成并衡量类别条件分布的保真度。ABIDE、ADNI、OASIS-3 主指标是 α,β-F1 和协方差对齐等。 | 论文的生成保真改善无法与诊断 AUROC 做同指标比较。未核到小 t 隐状态加线性头、对强静态 FC 同折取胜的表。[原文 §2.2、§3.1](https://arxiv.org/abs/2610.17014) |
| Gao 等，GeoMancer，arXiv:2510.04522 | 黎曼自编码器后的图潜表示，扩散兼做生成与预测。 | 预测覆盖通用图的回归与节点分类，表 3 有 GraphGPS 对照。 | 节点分类用通用图数据，证据无法直接回答 fMRI 同队列分类问题。[方法与表 3](https://openreview.net/pdf?id=QQqDBRRslp) |

本轮未核到 **GraphGPS 小噪声步冻结特征在同一批 fMRI 人员、同折超过 Pearson + LR 或训练折参考点 TG0-LW + LR** 的证据。若后续要测，最小设计可固定一层 GPS、数据与现行头，将「小噪声一步后读出」与「零噪声同模型」「同噪声纯输入变换 + LR」「Pearson」「TG0-LW」并列。优先区分预测目标：只在上三角对称扰动并保留可见边属于条件补边；若从切空间反映射回相关矩阵，应复原单位对角、核对正定性，并确保推断时不给真诊断或被遮边。图结构和损失应与同协议对照一起登记。这里仅作调研。
