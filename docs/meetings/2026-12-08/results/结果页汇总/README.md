# 12 月 8 日组会 PPT 结果页 · 午间快照

本页记录北京时间 12-07 12:00 的午间快照，服务器在 12-07 12:02:51 开始归档。后续组会结果页滚动更新。“已验证”指截止前通过汇总验收，“进行中”指当时在训练、读出或来源核验，“待验证”包括候排、保护停或证据不足。单种子已验收仍按初步结果报告。全体和 1:1 外部读出只用于报告泛化。

CSV 的 `source` 列给出聚合 JSON 文件及 JSON Pointer。根文件为[午间聚合快照](../../../2026-12-05/task11-noon-1207.json)和[早期验收汇总](../../../2026-12-05/weekend-results.json)。AUC 和分类比例采用 0–1，REST2 解释率的单位为 %，REST2 差的单位为百分点。`ci_low/ci_high` 的含义按所在表区分下采样、同人自助或直接重建区间。空值表示该口径没有已验收数值。

| PPT 主题 | 汇总 CSV | 组会原页 | 口径 |
| --- | --- | --- | --- |
| 开发 5 折 | [development.csv](development.csv) | [原页](../M1.md) | 同一患者同一外折。每个种子先算五折，再汇总。表内 B 是三种子。 |
| 外部原比例 | [external-original.csv](external-original.csv) | [原页](../外部泛化总览.md) | 五项指标，带 HCP-Aging 外部 REST2。 |
| 外部 1:1 | [external-balanced.csv](external-balanced.csv) | [原页](../外部阈值指标.md) | 共用 2,000 次无放回下采样，覆盖全部可验收模型。 |
| 外部配对 | [external-paired.csv](external-paired.csv) | [原页](../外部测试.md) | AUROC、ACC、平衡准确率分别与 B11、切空间作同人比较。 |
| TG1 / 层数 | [tg1-depth.csv](tg1-depth.csv) | [原页](../TG1.md) | 层数与 Pearson 参照、两个切空间目标臂和配对。层数原表见 [M4](../M4.md)。 |
| 任务单 17 | [task17.csv](task17.csv) | [原页](../M2.md) | InfoNCE 权重、逐轮记录、同图和跨图双向认人、REST2 及分类。 |
| 任务单 18 | [task18.csv](task18.csv) | [原页](../M7.md) | 核验进度、覆盖数、同人错误互补及登记判据有关指标。 |
| 任务单 19 | [task19.csv](task19.csv) | [原页](../ABCD.md) | FC 分布、固定验证、CKA、旧组和新 2×2。采集元数据见 [台账](../../../2026-12-06/task19/acquisition.md)。 |
| 未见图谱 | [held-out-atlas.csv](held-out-atlas.csv) | [原页](../留出图谱.md) | 联合剔除 CC200 与 CC200sphere 的内部结果，外部次要端点另见外部表。 |

## 冻结时未出分及作业状态

| 主题 | 项目 | 人群 | 状态 | 证据说明 | CSV |
| --- | --- | --- | --- | --- | --- |
| TG1 与层数 | C4 | — | 待验证 | 原 4 层 E4 失稳停止，无 E20 | [tg1-depth.csv](tg1-depth.csv) |
| TG1 与层数 | TG1-tgt-C3ns | — | 已验证 | accepted | [tg1-depth.csv](tg1-depth.csv) |
| TG1 与层数 | TG1-tgt-C3 | — | 已验证 | accepted | [tg1-depth.csv](tg1-depth.csv) |
| 任务单 17 · 认人对比 λ | ID-C3ns-lambda0.01 | — | 已验证 | complete | [task17.csv](task17.csv) |
| 任务单 17 · 认人对比 λ | ID1a-lambda0.01 | — | 已验证 | complete | [task17.csv](task17.csv) |
| 任务单 17 · 认人对比 λ | ID-C3ns-lambda0.001 | — | 已验证 | complete | [task17.csv](task17.csv) |
| 任务单 19 · ABCD 排查 | J5-eq | — | 待验证 | 旧臂 E10 偏离，结果作废 | [task19.csv](task19.csv) |
| 任务单 19 · ABCD 排查 | J5-eq-half | — | 已验证 | 读出已验收 | [task19.csv](task19.csv) |
| 任务单 19 · ABCD 排查 | C3ns-long-half | — | 进行中 | 在跑 | [task19.csv](task19.csv) |
| 任务单 19 · ABCD 排查 | J5-full-half | — | 进行中 | 在跑 | [task19.csv](task19.csv) |
| 留出 CC200 / CC200sphere | P0-C-s12 | — | 待验证 | 保护停，无 E20 | [held-out-atlas.csv](held-out-atlas.csv) |

## 与 Claude 12-06 思路总览核对

[思路总览](../../../../../lclaude/reviews/2026-12-06_14_week_thinking_overview.md) 的同口径项目按原文精度比较，[逐项核对 CSV](overview-check.csv)。若同一指标有差异，以冻结值为准。

| 项目 | 指标 | 冻结值 | 总览值与判断 |
| --- | --- | --- | --- |
| 切空间 | ADHD 站内 AUROC | 0.6824557225 | 总览 §7 为 0.683。有差异，采用冻结值。 |
| 切空间 | UCLA AUROC | 0.8755 | 总览 §7 为 0.876。有差异，采用冻结值。 |
| C2 | 外部 HCP-Aging REST2 % | 19.79615771 | 总览 §9（约数，按整百分点） 为 22。有差异，采用冻结值。 |

## 外部标记与参数量

COBRE 全体中，`BA−B11` 比较 B 三种子均值和 B11 单种子的平衡准确率，`AUC+B11` 比较 C3ns-half 与 B11 的 AUROC。两个比较的点值和区间可按 SZ COBRE｜外部分类（原比例）、参照 B11 在[外部配对表](external-paired.csv)查询。参数量见[第 11 页核验](../参数量.md)。
