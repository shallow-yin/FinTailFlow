# 已发布九折结果

对应 v0.2.0 的 C-pre：NFT Flow + Gate B，Mean128 执行。训练入口为默认分支的 `scripts/train_fold.py`。本目录只展示该模型与等权，保留收益、Sharpe、回撤和换手四项指标。

| 文件 | 用途 |
|---|---|
| [per_seed.csv](per_seed.csv) | 九折 × 五个采样种子的模型指标 |
| [per_fold.csv](per_fold.csv) | 每折模型均值与同期等权指标 |
| [summary.csv](summary.csv) | 首页的九折均值 |
| [provenance.json](provenance.json) | 原始 run、日期、源码/数据哈希和实验环境 |
| [verification.json](verification.json) | 已发布运行的日期、回放和奖励边界检查记录 |

先对每折模型的五个采样种子取均值，再对九折取算术均值。每折测试 252 个交易日，收益均扣 10 bps 单边换手成本。五个采样种子固定使用同一套本折权重，不是五次独立训练。

等权不依赖采样种子，使用同一测试日期和成本设置。年化净收益为折均值，不是串联九折收益后的 CAGR。

原始完整结果保存在[已发布结果快照](https://github.com/shallow-yin/FinTailFlow/tree/736f46d/results/independent)及 Release 产物中；精简表保留原始计算精度。首页未使用后续 G1_state 研究分支的指标。
