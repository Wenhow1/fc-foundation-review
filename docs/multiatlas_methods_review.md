# 多图谱 FC 模型的方法与实现对照

## 哪些论文对应咱们的哪些问题

昨天的两篇为 AREION 和 MV-BrainFM。老师的 references.zip 有三份论文，MV-BrainFM、BrainGFM 和 IEBGL。包中三个 PDF 均与项目解压件逐字节一致，MV-BrainFM 与昨天的 arXiv PDF 还具有相同的 SHA256。两批材料合起来是四篇不同的论文。下列结论来自论文方法、实验设置或作者源码；项目建议单列在末节。

### AREION：让脑区带属性，读出时保留脑区

所给 bioRxiv 版的图 2、区域属性编码公式（1）与下游预测段是重点。每个 ROI 提供 13 维属性：三个空间坐标的均值和标准差、前三个功能梯度的均值和标准差、区域体积。两端的区域编码进入连接 token，分层 Transformer 用遮挡任务预训练。冻结后逐图谱将 N 个区域向量展平，分类接 RBF-SVM，回归接岭回归。因此同一人同时输入多套图谱并融合分类，仍是咱们需要单独解决的问题。对照本轮，读出形式相似，但 FC 编码、区域元数据、训练规模和分类器均不同。[原论文](https://www.biorxiv.org/content/10.64898/2026.09.26.754551v1)

### MV-BrainFM：对齐先于求和

图 2、方法 III-A 至 III-C、表 III。FC 行经与图谱匹配的输入投影，ROI 坐标用 Fourier 特征表示，注意力利用空间距离。训练时将同一受试者不同图谱的节点软对齐到共享的 50 个 supernodes，并施加跨视图一致性约束。表 III 才在个体级把不同图谱嵌入相加，接线性预测头。论文 ABIDE 单视图主表 AUC 74.98，四图谱条件 77.93，后者组合为 Schaefer100、Schaefer200、AAL116、BASC122。作者有端到端下游微调，和咱们 436 人冻结线性探针的分数不能直接比较。源码的 RandomFourierPositionalEncoding 按 atlas 名注册 Linear(N,d)，接新图谱涉及输入分支或适配；论文四图谱表本身也没有验证逐人自然缺 1–4 套的病例混合。[论文](https://arxiv.org/abs/2603.20348) · [输入投影与坐标编码](https://github.com/AngusMonroe/MV-BrainFM/blob/bf884027955e978e5ca861ac6339b82b5e089a68/models/attention.py#L312-L361) · [节点软对齐代码](https://github.com/AngusMonroe/MV-BrainFM/blob/bf884027955e978e5ca861ac6339b82b5e089a68/models/ConsistancyEncoder.py#L100-L118)

### BrainGFM：多图谱预训练与下游适配

ICLR 2026，图 2 与方法 3。预训练混合多个图谱与队列，以图对比和遮挡重建学习共享骨干，并用 atlas/parcellation token 表示图谱身份。下游通过图提示和语言提示适配任务。作者发布的预训练构建器指定 meanmax_ln 读出和结构位置编码。论文重点是同一骨干如何适配不同图谱和疾病。将它作为“图谱身份是否应成为显式输入”的参照，比将它作为自然缺图谱晚期融合的现成实现更准确。[ICLR 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fdf5965c14708e90eba7f8f77d24ff4c-Abstract-Conference.html) · [作者预训练代码](https://github.com/weixinxu666/BrainGFM/blob/f9739d729d1e3d186486ef8056337867c5fcfcf3/BrainGFM_pretrain.py)

### IEBGL：知识进入拓扑和节点

CVPR 2026，图 2、方法 2.1–2.2 与实验设置。LITR 引入语言模型提供的脑区关系并学习修正拓扑；LASA 用检索的文献语义增强脑区表示。增强后的脑图进入图双向 Mamba。论文在相关疾病数据上使用 AAL116。它对应老师 PPT 中“让节点带有可解释的功能知识”的动机，依赖可靠的 ROI 身份。Sleuth 概念图、ROI 到概念的空间支持，以及每人拥有多少图谱，都仍是我们自己的实现和验证任务。[CVPR 论文](https://openaccess.thecvf.com/content/CVPR2026/html/Duan_IEBGLAn_Interpretability-Enhanced_Brain_Graph_Learning_Framework_with_LLM-Instructed_Topology_and_CVPR_2026_paper.html) · [作者仓库](https://github.com/CxImgLab/IEBGL)

## 补充的公开研究与源码

| 工作 | 实际输入和融合位置 | 对当前实验的意义 |
|---|---|---|
| Brain Network Transformer，NeurIPS 2022 | 固定图谱中每个 ROI 的整行连接谱作特征；节点软分配到多个簇，簇表示继续进入分类器。源码将保留下来的多组表示 reshape 后分类。 | 可作“保留连接对象＋保留多个输出区域”的单图谱对照。其输入宽度依赖节点数，直接复用同一输入层会遇到跨图谱维数问题。[论文](https://proceedings.neurips.cc/paper_files/paper/2022/file/a408234a9b80604a9cf6ca518e474550-Paper-Conference.pdf) · [读出代码](https://github.com/Wayfear/BrainNetworkTransformer/blob/8a588aadad0166209269fa114e5df4e42209e207/source/models/BNT/bnt.py#L89-L124) |
| AIDFusion，IEEE JBHI 2025 | 每套图谱单独注册输入层和图谱内编码分支；各分支的节点拼接后做跨图谱图卷积，并在对齐节点以及受试者间相似性上训练一致性。 | 真正的节点层融合，适合先在 436 人的齐全交集中对照。源码 forward 按预配置视图逐个索引，适配自然缺图谱要显式改数据通路。[论文](https://arxiv.org/abs/2410.08228) · [模型与视图循环](https://github.com/AngusMonroe/AIDFusion/blob/1e8eaf865802dba59394ef0197cb49390dd800dc/nets/aidfusion.py#L38-L131) |
| Khosla 等，NeuroImage 2019 | 从不同脑分区提取连接信息，分别训练预测器，再组合预测。研究也使用了随机脑分区和利用体素空间的 3D CNN。 | 提供决策层融合参照。我们可以在每折用训练者拟合各图谱原始 FC 分类器，再只汇总该测试者拥有的预测，作为基座方法需要超过的简单基线。这是项目改法。[论文](https://www.sciencedirect.com/science/article/pii/S1053811919304963) |
| Set Transformer，ICML 2019；HeMIS，MICCAI 2016 | 前者在可变长度集合上学习交互并用若干种子查询池化；后者把可用影像模态映到同一空间，再汇总现有模态。原任务分别是集合建模和缺模态分割。 | 可借鉴为“只遍历存在的图谱＋对缺项加 mask”，保留单图谱个体；两者本身都没有验证咱们的 FC 图谱缺失任务。[集合论文](https://proceedings.mlr.press/v97/lee19d.html) · [集合读出源码](https://github.com/juho-lee/set_transformer/blob/master/modules.py) · [HeMIS](https://arxiv.org/abs/1607.05194) |

## 对咱们下一轮的取舍

1. 先保留原始 FC 逐图谱线性预测，再聚合已有图谱的预测，作为覆盖自然缺视图的参照。融合层再复杂，也需要说明是否超过这个参照。
2. 优先检查编码输入是否保留“与谁连接”。一个可控候选是给每个 ROI 增加到固定 K 个已核实脑网络的平均有符号连接，仍在原图上消息传递。K 固定，因此不同 N 共用输入层。网络归属、模板与行序必须逐图谱对应；预训练时只用可见边，避免重建泄漏。对比现有统计输入时保持训练预算、分折和读出一致。这是基于上述方法提出的改法，尚未训练。
3. 在有信号的节点表示上比较当前单个全脑向量与多个软分配区域向量的读出，让不同 N 汇聚到固定 K 个位置。先验证只改变读出能否受益，再决定是否同时加入跨图谱区域一致性。自然 1–5 套仍按人分折；同一交集配对验证融合，在全人群另报覆盖和效果。
4. 本轮 436 人已多次用于开发。后续报告把同一五折的变化作为开发证据，另用预先锁定的独立人群验证最终选择。
