# Scope after cleanup (2026-12-04)

Only fold00 v2/SFT results and their initialization dependencies are retained. This document records the historical research protocol; it is separate from the current independent-fold v2 main results. Unrun multi-fold extensions are future work.

# 资产子集多峰 Teacher 协议（C-pre 版本，修订稿）

状态：代码已实现（2026-12-03）。fold00 的首版实验已完成，结论是：
多峰确实学出来了，但 Teacher 可行域与 C-pre 不一致，导致模式集中在
BIL/低波动资产，且 Best-of-K 在样本外反而降低收益。因此本修订稿只做
三件事：

1. 恢复 C-pre 的可行域与风险目标：\(w_i\le 30\%\)、\(w_{\mathrm{BIL}}\le 20\%\)；
2. 子集从 Top-3 改为 Top-4（可选 Top-5），因为 Top-3 在 30% 上限下不可行；
3. 学完多峰 FM 后**直接进入原 NFT**，执行只用 Mean，不再做 Best-of-K。

不新增网络、Critic 或复杂 Rolling 机制。Market Flow、Policy Flow 主干结构、
FM Loss、NFT Loss、Rolling Adapter 均不修改。

## 1. 为什么改成 Top-4/Top-5

原有约束是

\[
w_i\le 0.30,\qquad w_{\mathrm{BIL}}\le 0.20,\qquad
\sum_i w_i=1,\quad w_i\ge 0.
\]

三个资产最多只能提供

\[
3\times 30\%=90\%<100\%,
\]

所以 Top-3 子集不可行。四个非 BIL 资产最多 120%，三个非 BIL 加 BIL 最多
\(3\times30\%+20\%=110\%\)，均可容纳单纯形。默认 `--subset-size 4`
（210 个子集）；`--subset-size 5`（252 个子集）可选。

## 2. Teacher 目标：沿用 C-pre 的 risk_budget_target

实现位置：`src/fintailflow/experiments/asset_subset_teacher.py`、
`src/fintailflow/experiments/ewma_teacher.py`。

默认 `--teacher-objective risk_budget`：

- 直接调用 C-pre 原有的 `risk_budget_target`；
- EWMA 期望净收益减换手成本；
- 年化波动预算 `risk_budget=10%`；
- 单资产 30%、BIL 20% 上限；
- 每个子集只改变可行域，不引入新的风险模型。

C-pre 的 Teacher 本身是静态目标重复五个交易日，因此这里也返回
\([5,A]\) 的重复轨迹。若需要逐日不同的轨迹，可改用
`--teacher-objective scenario`：它保留早先的场景效用求解器，但同样通过
投影施加 30%/20% 上限。默认仍走 C-pre 的 risk-budget 目标。

每个状态对 210（或 252）个子集分别求解，然后用统一五日场景效用
`J_s(W)` 排序、筛选和赋概率：

\[
p_k(s)=\frac{\exp(J_s(W_k)/T)}
{\sum_j\exp(J_s(W_j)/T)}.
\]

`--teacher-temperature 0` 取保留 Teacher 效用的一个标准差；给定正数时
按五日效用单位解释。默认保留 top-3 个 Teacher；`--teacher-utility-margin`
可丢弃明显低效的解，默认 0 表示只按数量截断。

现金类资产没有被排除；BIL 仍然可以作为防御资产，只是权重上限为 20%，
不能占据整个策略空间。

## 3. Dataset 终点采样与 FM

训练样本从 \((s, W^*)\) 变为 \((s,\{W_1^*,\ldots,W_K^*\})\)：

1. 每个 epoch（或 batch）从 \(p(s)\) 抽一个 \(k\)；
2. \(x_1=\operatorname{Encode}(W_k^*)\)，编码仍用原来的 centered logits；
3. \(x_0\sim\mathcal N(0,I)\)，插值和速度目标完全沿用原 FM 损失：

\[
x_\tau=(1-\tau)x_0+\tau x_1,\qquad
\mathcal L_{\mathrm{FM}}=\mathbb E\|v_\theta(x_\tau,\tau,s)-(x_1-x_0)\|^2.
\]

严格零仓位用 `--teacher-zero-floor`（默认 \(10^{-4}\)）做编码平滑；
Teacher 档案本身保存精确零仓位。

训练位置：`scripts/run_cpre_multimodal.py`。

- 默认从 C-pre 的 **pre-NFT** `*_fm_only.pt` 初始化，并从该策略收集状态，
  使多峰 FM 与 C-pre 的差异主要来自 Teacher 数据；
- `--initialize cpre` 可从归档 `*_nft.pt` 继续；
- 默认 `--trainable all`，微调除 scenario encoder 外的参数；`rolling` 是
  C-pre Stage-2 适配器更新的严格对照；
- 验证期每 `--validation-frequency` 轮用完整连续验证区间和 Mean 执行选
  checkpoint；测试期不参与选择。

## 4. 学完多峰后直接 NFT

默认 `--nft mc`：多峰 FM 训练完成后，从验证选中的多峰 FM checkpoint 出发，
收集该策略的 on-policy 状态，直接运行 C-pre 原有 Stage-4 NFT：

- 奖励仍是 `candidate_rewards`：20 日闭环净收益减风险，成本只扣一次；
- 每个候选从相同初始状态独立 rollout，不先平均 128 个候选；
- 正负速度、BC-relative advantage、reference velocity、EMA old policy、
  gate 全部沿用原实现；
- `mc` / `qmc` 只改变候选噪声，不改变奖励、损失、分支长度或优化器。

NFT 输出目录默认 `<fold out>/nft/`，保存 `r0.pt`（多峰 FM）及
`r1.pt`、`r2.pt`。

执行评估保留两种规则：

- **Random**：生成式策略的主要机制评估，检查整条策略分布是否被 NFT
  改善；
- **Mean128**：稳健执行评估，降低单个随机候选的方差。

Best-of-K 不再作为主路径。第一轮先用 5 个评估种子观察，不重新训练；
结果稳定后再扩展到 20 个。种子只改变候选生成噪声和 Random 选择，不改变
checkpoint。

部署方式只能在验证期决定。`scripts/evaluate_multimodal_seeds.py` 对现有
checkpoint 补做多 seed 的 Mean/Random 回测，并按验证期
`validation_objective` 选择执行方式与 checkpoint；测试期只报告选中方案，
不参与选择。

```bash
python scripts/evaluate_multimodal_seeds.py \
  --fold fold00 \
  --run-root artifacts/multimodal_teacher_v2 \
  --executions mean,random \
  --k-candidates 128 \
  --seed-count 5
```

输出 `eval_seeds/per_seed.csv`、`summary_mean_std.csv`、
`validation_selection.csv` 和 `deployment_selection.json`。

## 5. 实验与四折

| 实验 | 多峰 Teacher | NFT | 执行 |
|---|---|---|---|
| A | × | 原 C-pre | 原设置（单样本） |
| B0 | × | × | Random + Mean128（原始单 Teacher FM 归因对照） |
| B | ✓ | × | Random + Mean128 |
| C | ✓ | ✓（原 Stage-4） | Random + Mean128 |

A 由同一个运行输出，并额外报告 C-pre 的 Mean K=8 / K=128 控制结果。
四折、数据切分、10 bps 成本、Rolling 协议和门控保持不变。

```bash
# 单折：多峰 FM -> 原 NFT -> Mean 评估
python scripts/run_cpre_multimodal.py --fold fold00 --mode all --nft mc

# 四折汇总
# Historical four-fold launcher removed; no new runs are started here.
```

主要输出：

- `teacher_bank.npz`：每个状态的 Teacher 计划、子集、效用、概率，以及全部
  子集的解和效用；
- `teacher_diagnostics.csv`：每状态保留模式数、效用、概率熵；
- `history.csv`、`selected.pt`、`latest.pt`；
- `nft/r1.pt`、`nft/r2.pt`、`nft/gradient_audit.csv`；
- `performance.csv`、`daily_*.csv`：A/B0/B/C 结果。

## 6. 多峰诊断

实现位置：

- `src/fintailflow/experiments/multimodal_diagnostics.py`
- `scripts/run_multimodal_diagnostics.py`

固定一个计划新生状态，用同一组 512 个初始噪声分别驱动原始 FM 和多峰 FM，
报告 PCA 二维投影、Top-3 组合频率、HHI 和 Teacher Utility Gap。

```bash
python scripts/run_multimodal_diagnostics.py \
  --fold fold00 \
  --checkpoint original-fm=artifacts/etf10_wf_00_conditional_rolling_tempmid_fm_only.pt \
  --checkpoint multimodal-fm=artifacts/multimodal_teacher/fold00/selected.pt \
  --samples 512
```

fold00 首版已经显示：多峰 FM 的 Top-3 组合数从 11 增至 104，首日两两 L1
从 0.10 增至 1.58，HHI 从 0.14 增至 0.54。多样性确实存在；问题是经济
可行域和选择规则，而不是流没有学到多峰。

## 7. 明确限制

- 子集搜索只是 Teacher 标签生成器，不证明某个 Top-4 子集在样本外最优；
- 每个状态只有 32–64 条因果场景，五日效用和概率仍有蒙特卡洛误差；
- `teacher-zero-floor` 是有意的编码平滑，不是经济仓位；
- 多峰 FM 训练是离线 FM 适配；若需要交替 Stage-2，应单独预注册，不能
  在同一轮里事后切换；
- fold00 首版显示 Best-of-K 在原始 FM 和多峰 FM 上都降低了样本外收益，
  因此修订稿不再使用 Best-of-K；这是基于一次开发折的诊断，不是最终结论；
- 最终判断仍以四折、固定切分和未用于调参的测试区间为准。
