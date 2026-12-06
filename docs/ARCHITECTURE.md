# 设计与实现

本页对应默认分支的 v0.2.0 训练协议。系统把未来收益情景、多日配置计划与逐日执行状态分开建模，再通过闭环轨迹连接。

## 数据与状态

资产顺序固定为 `SPY EFA EEM VNQ TLT IEF LQD GLD DBC BIL`。决策状态包含当前漂移持仓、剩余计划、有效期 mask、计划年龄与滞后市场反馈。

- HOLD：不交易，持仓权重随当日价格自然漂移。
- KEEP：执行剩余计划的下一项配置，计算对应换手成本。
- REVISE：替换剩余计划并执行新目标。

## 训练链路

```text
Market Flow → 64 proposal / 64 scoring scenarios
                       ↓
风险预算 Teacher → Direct V3 BC → on-policy BC
                       ↓
Gate A → Rolling Adapter / Gate B 交替训练
                       ↓
DiffusionNFT：20 日训练期续行，冻结 Gate B
                       ↓
C-pre：NFT Flow + Gate B → Mean128 → 日级回测
```

Rolling Adapter 对剩余计划、市场变化和模式条件进行编码；生成与执行均使用相同的条件采样接口。Mean128 是 128 条候选计划的算术平均，不使用 scoring 情景筛选候选。

## 工程约束

1. 每折独立拟合 Market、策略、Gate 和标准化统计量。
2. NFT 奖励分支止于本折训练区间，验证/测试的真实收益不参与训练。
3. 每折独立目录保存 checkpoint、配置和 manifest，并记录数据/源码哈希。
4. 独立进程重载模型、编码器及 scaler，逐日对齐动作与收益。

## 代码阅读顺序

| 入口 | 内容 |
|---|---|
| [train_fold.py](../scripts/train_fold.py) | 九折日期边界、阶段编排和失败状态 |
| [conditional_rolling.py](../src/fintailflow/models/conditional_rolling.py) | 条件网络与 Rolling Adapter |
| [train_conditional_fold.py](../scripts/train_conditional_fold.py) | 学生轨迹、Adapter、Gate 与 NFT |
| [closed_loop.py](../src/fintailflow/experiments/closed_loop.py) | 剩余计划及三种动作语义 |
| [evaluate_fold.py](../scripts/evaluate_fold.py) | checkpoint 重载一致性 |
| [evaluate_seeds.py](../scripts/evaluate_seeds.py) | 固定权重下的 Mean128 评估 |

研究分支中的 gate-free NFT / G1_state 是后续协议，与这里的已发布结果分开记录。
