# 模型权重与读取方式

[模型权重 Release](https://github.com/Wenhow1/fc-foundation-review/releases/tag/fc-checkpoint-20261208)展示目前可下载的文件。可先从现行对照 [C3ns-s11-half E20](https://github.com/Wenhow1/fc-foundation-review/releases/download/fc-checkpoint-20261208/C3ns-s11-half-E20-model.pt)开始。

C3ns-s11-half 是组会使用的一层 GPS、去掉 SimSiam 的对照，训练 20 轮（4,660 步），种子 11，每人峰值学习率 5e−5。公开文件 73,606,977 字节，54 个张量，SHA-256 为 `c5941fa9da548a8e47d026d40d7f67b2e0ceca32a8195d4f64a162271b791f3e`。

```python
import torch

state = torch.load("C3ns-s11-half-E20-model.pt", map_location="cpu", weights_only=True)
for name, tensor in state.items():
    print(name, tuple(tensor.shape), tensor.dtype)
```

结合[模型构造](scripts/task9/train14.py)、[检查点绑定](scripts/task9/frozen_checkpoint.py)和[评价入口](source-guide.md)阅读。导出逐项核对原存档中的同名模型张量。模型文件只含白名单内的张量，没有优化器、每轮历史、随机数状态、样本或批次清单、逐人特征、对比队列内容。本批 19 份已全部上传，[逐件下载与 SHA-256 核验回执](model-weights-downloads.md)列出所有入口。

[本批导出目录](model-weights-catalog.json)提供 19 份来源校验通过的 E20 张量文件的模型名称、种子、累计步数、张量数、轮廓维度和 SHA-256。目录也记录本次查询未拿到 E20 的 Y1。每个 Release 文件已按[下载清单](model-weights-downloads.md)核验。
