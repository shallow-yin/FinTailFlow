# FinTailFlow

**面向投资组合决策的条件流生成模型：九折独立训练、滚动计划、学习式门控与可复现评估。**

A reproducible research and engineering project for conditional flow portfolio policies.

本项目探索如何把生成式模型输出的多日资产配置计划，转换为每天可执行的持有、延续或修订决策。项目展示既包含模型实验，也包含训练/部署一致性修复、时间泄漏审计、独立实验编排和结果追溯。当前九折实验已完成；这是研究项目代码与实验记录，不宣称已经发表论文。

## 项目概览

- **数据**：10 个 ETF 的复权日收益，固定顺序 `SPY EFA EEM VNQ TLT IEF LQD GLD DBC BIL`。
- **任务**：生成 5 日配置计划，每日根据持仓、剩余计划和市场反馈执行 HOLD / KEEP / REVISE。
- **方法**：Market Flow 生成场景，风险预算 Teacher 提供监督，Direct V3 BC 与 on-policy BC 初始化策略，Rolling Adapter 学习剩余计划条件，NFT 微调策略并以冻结 Gate B 执行。
- **协议**：九折滚动窗口，每折 2016 / 252 / 252 个训练、验证、测试交易日；10 bps 单边换手成本。
- **工程**：每折从头训练，独立缓存、权重和标准化统计量；记录源码/数据哈希、随机种子及运行环境；从新进程重载 checkpoint 验证推理。

## 方法与完整流程

```text
调整后价格 → 对齐收益序列
    → 本折 Market Flow → 128 条场景（64 proposal + 64 scoring）
    → 风险预算 Teacher → Direct V3 BC → on-policy BC
    → 本折 Gate A → Rolling Adapter / Gate B 交替训练
    → NFT（条件采样 + 冻结 Gate B 续行，奖励分支限于训练期）
    → NFT + Gate B 推理 → 新进程重载核验 → 同期基线评估
```

C-pre 明确定义为 **NFT Flow + Gate B**。Gate C 刷新后的 C-post 是单独的消融比较。多峰 Teacher / SFT 是另一条保留的探索支线，见[多峰协议](docs/multimodal_asset_subset_protocol.md)。

## 已完成的九折结果

下表是**九折指标的算术均值**，不是把收益拼接后的 CAGR；每折测试 252 日。所有方法按相同测试日期比较，收益已扣交易成本。

| 方法 | 年化净收益 | Net Sharpe | 最大回撤 | 日均换手 |
|---|---:|---:|---:|---:|
| A: gate + CL-BC | 6.29% | 0.720 | 10.94% | 1.13% |
| B: gate + Rolling FM | 6.41% | 0.717 | 10.65% | 1.03% |
| C-pre: NFT + Gate B | 6.46% | 0.726 | 10.82% | 1.07% |
| C-post: NFT + Gate C | 6.53% | 0.727 | 10.86% | 1.09% |
| Equal Weight | 6.27% | 0.801 | 8.18% | 0.27% |
| Inverse Volatility | 2.49% | 2.110 | 1.00% | 0.38% |
| EWMA Teacher | 6.82% | 0.841 | 8.15% | 0.20% |
| On-policy Direct V3 BC | 4.75% | 0.588 | 11.09% | 2.68% |

当前 C-pre 的平均年化净收益略高于等权，但低于 EWMA Teacher；Sharpe 和回撤也没有全面优于简单基线。项目的主要实证贡献是明确、修复并验证执行协议，而不是声称复杂模型已经取得稳定优势。风险预算与持仓上限用于 Teacher 监督，部署执行未作硬投影，违规比例在完整结果中保留。

- [逐折指标](results/independent/summary_by_fold.csv) · [均值与全部风险指标](results/independent/summary_mean.csv)
- [日期、重载与奖励边界核验](results/independent/verification.json) · [运行来源清单](results/independent/fold_manifest.csv)
- 每折子目录保存原始日级轨迹、配置、训练历史与奖励审计；保留原始标签，展示表单独记录标签映射。
- 原始基线 `Direct V3 NFT` 与 `Direct V3 BC` 的日级结果及参数相同（该基线未做 NFT），因此不重复计入；实际 controller 来自 on-policy BC。
- 已收录[固定 checkpoint 的采样种子附录](results/independent/supplementary_sampling_seeds.csv)：每折 5 个 seed offset，比较 single 与 mean128；它不是独立训练种子实验，也不改变上表口径。

## 快速复现

Python ≥3.10；实验环境和具体库版本记录于每折 manifest。CUDA 用于完整训练。

```bash
python -m pip install -e '.[dev]'
# 按 data/README.md 准备数据
CUDA_VISIBLE_DEVICES=0 python scripts/train_fold.py 0
# 其他折使用相同入口，可指定独立 GPU 并行运行
CUDA_VISIBLE_DEVICES=1 python scripts/train_fold.py 1
# 仅检查命令，不执行训练
python scripts/train_fold.py 0 --dry-run
# 汇总已完成的九折结果
PYTHONPATH=src python scripts/summarize_results.py
# 从本次运行目录重载权重，核验日级推理
PYTHONPATH=src python scripts/evaluate_fold.py runs/independent/fold00/<run-id> --data data/etf10_daily_returns.csv
# 测试
PYTHONPATH=src python -m pytest tests
```

每次训练创建唯一目录，默认从头执行全部阶段，不隐式复用其他折产物。各折使用相同超参数，只有日期窗口改变。[完整流程与命令](docs/WORKFLOWS.md)。

## 仓库结构

```text
src/fintailflow/       模型、损失、执行状态和共享训练逻辑
scripts/              训练、推理、汇总和诊断入口
configs/              产物完整性清单及历史配置
results/independent/  当前九折主结果与来源证据
results/multimodal/   多峰探索结果与诊断
results/legacy/       旧版本摘要，仅作经验记录
checkpoints/          本地模型文件；大文件通过 Release 发布
data/                 raw / processed / cache，本地数据不进入源码 Git
runs/independent/     每折独立运行；下载的运行包也解压至此
docs/lessons/         失败分析、审计经验与设计取舍
tests/                状态更新、时间索引、条件采样等回归测试
```

源码、结果表和文档进入 Git；模型/缓存作为 [Release 附件](https://github.com/shallow-yin/FinTailFlow/releases/tag/v0.2.0-independent-folds) 发布。原始行情数据单独准备，见[数据说明](data/README.md)。

## 关键经验与工程能力

1. [训练—部署执行一致性](docs/lessons/01_execution_consistency.md)：Adapter 被绕过、无 Gate 奖励续行和 Gate 特征错位的定位与修复。
2. [实验协议与结果追溯](docs/lessons/02_experiment_integrity.md)：跨边界奖励、每折独立性、随机种子、重复基线和可重载验证。
3. [多峰模型的经验](docs/lessons/03_multimodal_findings.md)：模式多样性、经济约束与执行规则之间的区别。

[项目成果导览](docs/PROJECT_OVERVIEW.md) · [历史审计](docs/AUDIT.md) · [局限与待办](docs/LIMITATIONS.md)

目录组织参考 [FinRL](https://github.com/AI4Finance-Foundation/FinRL) 与 [Qlib](https://github.com/microsoft/qlib) 的源码、工作流、文档和测试分层；未复制其方法实现。
