<div align="center">

![FinTailFlow — Conditional Flow Portfolio Policies](docs/assets/hero.svg)

**从市场情景到多日计划，再到逐日可执行的组合决策。**

Conditional Flow Matching · Rolling Plans · Closed-loop Execution

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Flow%20Matching-EE4C2C?logo=pytorch&logoColor=white)
![Protocol](https://img.shields.io/badge/Evaluation-9%20Walk--Forward%20Folds-0F766E)

[设计与实现](docs/ARCHITECTURE.md) · [运行指南](docs/WORKFLOWS.md) · [实验结果](results/published/README.md) · [模型下载](https://github.com/shallow-yin/FinTailFlow/releases/tag/v0.2.0-independent-folds)

</div>

## 项目解决什么问题

生成一个资产配置向量只是起点。真实执行还需要处理持仓随价格漂移、旧计划剩余期限、市场反馈以及交易成本。FinTailFlow 将这些因素接入闭环：生成 **5 日配置计划**，每天选择 **持有 HOLD、延续 KEEP、修订 REVISE**，让模型输出对应到明确的交易动作。

项目覆盖数据处理、条件生成模型、行为克隆、Rolling Adapter、DiffusionNFT 训练、门控执行和九折滚动回测。

## 核心设计

| 模块 | 实现 | 解决的问题 |
|---|---|---|
| 市场情景 | Market Flow；64 条 proposal + 64 条 scoring 情景 | 用条件情景表示未来多日收益 |
| 计划生成 | 风险预算 Teacher → Direct Asset-token Flow → on-policy BC | 从当前持仓学习多日配置计划 |
| 滚动适配 | Rolling Adapter 接收剩余计划、mask、age 与反馈 | 让策略理解已经执行过的计划 |
| 策略优化 | DiffusionNFT；20 日闭环奖励分支 | 在真实持仓演化与成本下优化策略 |
| 执行与验证 | HOLD / KEEP / REVISE；Mean128；独立进程回放 | 将生成计划变为可核验的日级决策 |

**数据与协议：**10 个 ETF，九折独立训练；每折 2016 / 252 / 252 个交易日用于训练、验证、测试；交易成本为单边换手的 10 bps。

## 与等权组合的对照

下面展示 **已发布 v0.2.0 的 C-pre（NFT Flow + Gate B）**，使用 Mean128 执行。模型先在每折的 5 个采样种子上取均值，再对九折取算术均值；等权使用相同测试日期和交易成本。采样种子不代表独立训练种子。

| 策略 | 年化净收益 | Net Sharpe | 最大回撤 | 日均换手 |
|---|---:|---:|---:|---:|
| **FinTailFlow · Mean128** | **6.58%** | 0.751 | 10.79% | 0.43% |
| Equal Weight | 6.27% | 0.801 | 8.18% | 0.27% |

数据来源：[逐折指标](results/published/per_fold.csv) · [逐种子指标](results/published/per_seed.csv) · [运行来源](results/published/provenance.json)。表中年化收益为折均值，不是跨折拼接后的 CAGR。

> 版本说明：本页对应已发布版本；后续 gate-free NFT / G1_state 重构位于 [研究分支](https://github.com/shallow-yin/FinTailFlow/tree/codex/research-portfolio-v0.2.0)，其结果不混入本表。

## 值得看的工程实现

- **时序边界：**按时间切分数据；NFT 分支必须满足 `state_index + branch_days <= train_days`。
- **独立实验：**每折创建独立模型、缓存、归一化统计量与运行目录，支持通过 `CUDA_VISIBLE_DEVICES` 分配 GPU。
- **状态执行：**显式维护 plan、age、mask 与漂移持仓，记录交易成本和日级净收益。
- **结果追溯：**manifest 记录源码与数据 SHA256、种子、环境及阶段状态；从新进程重载权重并核对逐日动作和收益。

代码入口：[训练编排](scripts/train_fold.py) · [滚动训练](scripts/train_conditional_fold.py) · [独立回放](scripts/evaluate_fold.py) · [采样评估](scripts/evaluate_seeds.py)。

## 快速运行

```bash
python -m pip install -e '.[dev]'

# 按 data/README.md 准备数据后，检查单折配置
python scripts/train_fold.py 0 --dry-run

# 单折 smoke test / 完整训练
CUDA_VISIBLE_DEVICES=0 python scripts/train_fold.py 0 --smoke
CUDA_VISIBLE_DEVICES=0 python scripts/train_fold.py 0

# 从产物目录重载，验证逐日执行
PYTHONPATH=src python scripts/evaluate_fold.py runs/independent/fold00/<run-id>

# 回归测试 / 重新计算首页结果
PYTHONPATH=src python -m pytest tests
python scripts/summarize_results.py
```

[数据准备](data/README.md)与[完整运行指南](docs/WORKFLOWS.md)说明输入文件、Mean128 评估与模型下载。完整训练需要 CUDA；具体实验环境记录于[来源文件](results/published/provenance.json)。

## 代码导航

```text
src/fintailflow/       模型、训练目标、数据与执行状态
scripts/              训练、回放、评估与结果汇总入口
tests/                时间索引、条件采样和执行语义测试
docs/                 架构说明与运行指南
results/published/    首页对应的精简结果与来源记录
data/                 行情准备说明；原始数据保持本地
checkpoints/          Release 权重与缓存下载说明
```
