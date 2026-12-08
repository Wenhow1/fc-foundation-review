# 从组会结论追到实现

这份读本对应研究仓源码 `d444c3e6b8c743b146c6a66ad2910f4d4bdc07be`。从[项目历史](research-history.md)、[12 月 8 日会后纪要](docs/meetings/2026-12-08/recording/next-week.md)和[结果索引](docs/meetings/2026-12-08/results/README.md)开始，再按问题查对应脚本。历史日期的任务单与评审说明当时登记了什么，正式结果以同口径汇总表为准。

| 核对什么 | 建议先读 |
|---|---|
| 遮挡后的轮廓、网络均值和边特征怎么构造，三个输入投影怎样拼接 | [V2 模型](scripts/task6/v2_model.py)、[训练入口](scripts/task6/v2_train.py)、[遮挡不变性](scripts/task25/leak.py) |
| 现行一层模型、不同训练作业如何绑定真实权重 | [模型构造](scripts/task9/train14.py)、[权重入口](scripts/task9/frozen_checkpoint.py) |
| 两次扫描的设计期重建指标按什么分母算 | [72 人 REST2](scripts/task6/design_rest2_72.py)、[组会对照表](docs/meetings/2026-12-08/results/M2.md) |
| 规则 (b)、公共区和原生展开有什么区别 | [AAL116 公共区读出](scripts/task9/common116.py)、[公共区结果](docs/meetings/2026-12-08/results/公共区读出.md) |
| 逐行解码器 D1 与去 Yale 的 Y0/Y1 改在哪里 | [任务单 25 实现](scripts/task25/arms25.py)、[读出回执](docs/meetings/2026-12-08/task25/README.md) |
| BrainGFM 与现行模型微调协议怎么对齐 | [BrainGFM 入口](scripts/task25/brain_gfm.py)、[稳定微调入口](scripts/task25/tuning.py)、[对照可行性](docs/meetings/2026-12-08/results/对照可行性.md) |

[源码与报告索引](public-source-index.txt)列出镜像中的主要文件。读取长页遇到截断，优先打开独立章节、对应汇总 CSV 和较短的脚本。正式运行依赖各数据集的权限、已锁定的人员划分、图谱几何文件和私有输入目录。这里的源码可用于审阅实现和追溯指标，其机器相关占位路径需要按复现环境配置。
