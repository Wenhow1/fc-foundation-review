# Gemini 过夜验收快照

北京时区服务器取数时间 2026-12-08T23:22:04。

完成数只计入通过校验的落盘汇总。无结果的文件保留进度。固定地址使用这次提交的完整 SHA。

| 项目 | 已完成 | 已验收资料 |
|---|---:|---|
| Y1 | E20、配对均已落盘 | [训练与读出](y1.json) |
| 残差筛查 | 6/6 | [结果和状态](residual.json) |
| 固定映射 | 10/12 | [结果和状态](fixed-overlap.json) |
| 瓶颈 MLP | 0/6 | [结果和状态](bottleneck.json) |
| FT25 | 0/3 | [结果和状态](ft25.json) |
| Rand-FT25 | 0/3 | [结果和状态](rand-ft25.json) |
| BrainGFM 提示微调 | 6/7 | [结果和状态](braingfm.json) |
| 1V-32 | 0/4 | [结果和状态](oneview32.json) |

目标站内五折未启动。已验收外部队列仅报告泛化。F-B 等文皓决定。

- [瓶颈 MLP 预登记](../cpu-followups/README.md)
- [历史实验与目标站内五折草案](../cpu-followups/history-and-site-protocol.md)
- [ADHD、UCLA 与脑图扩散文献](../cpu-followups/literature.md)
- [GPU 队列与现场](status.json)
