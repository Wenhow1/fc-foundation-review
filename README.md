# FC Foundation 公开阅读资料

以静息态功能连接（FC）训练跨图谱共享编码器，比较遮挡重建、跨扫描个体偏差解释率和疾病分类。研究问题是，怎样从 FC 提取更有用的个体和疾病信号，以及哪些额外扫描或图谱信息能带来稳定收益。

组会日期为 2026 年 12 月 8 日。结果和会议记录从原项目 main 的 07b052bd 导出。现场 PPT 是原第 7 版，会后数值以汇总页为准。

- [11 月 10 日至 12 月 8 日研究历程与老师指导](research-history.md)
- [项目背景、方法、口径和已验收结果](project-overview.md)
- [12 月 8 日组会纪要](docs/meetings/2026-12-08/recording/README.md)与[会后研究方向](docs/meetings/2026-12-08/recording/next-week.md)
- [现场 PPT 第 7 版，51 页](1208-meeting-v7.pptx)
- [下游五折和外部测试结果索引](docs/meetings/2026-12-08/results/README.md)
- [会后追问与补实验](docs/meetings/2026-12-08/results/追问排查.md)与[汇总 CSV](docs/meetings/2026-12-08/results/追问排查.csv)
- [任务单 14 重建 FC](docs/meetings/2026-12-08/results/重建FC.md)、[TG1 切空间目标](docs/meetings/2026-12-08/results/TG1.md)、[外部泛化总览](docs/meetings/2026-12-08/results/外部泛化总览.md)
- [任务单 25 回执](docs/meetings/2026-12-08/task25/README.md)与[最新聚合数值](docs/meetings/2026-12-08/results/任务单25汇总.json)
- [BrainGFM 与其他发表模型的同队列对照](docs/meetings/2026-12-08/results/对照可行性.md)
- [多图谱方法文献核对](docs/meetings/2026-12-04/literature/01-multi-atlas-fusion.md)与[未见图谱比较](docs/meetings/2026-12-04/literature/02-unseen-atlas-input.md)

资料按固定提交导出。代码文件用于核查实现，章节内部分相对链接指向原项目。外部测试用于泛化报告。本文的可学习融合指分类损失参与训练的表示层或网络内组合。

[源码、任务单和指标追溯指南](source-guide.md) · [公开源码与报告文件索引](public-source-index.txt)

[模型权重和 SHA-256](model-weights.md)

[组会后研究问题、ICML 原文与下一步对照](fc-direction-review.md)

[Gemini 文献评审与留给 Claude 的复核题](gemini-review-for-claude.md)

[12 月 8 日 21:42 AutoDL 实况、后续排班与 Gemini 待决项](docs/meetings/2026-12-08/task25/queue-snapshot.md)
