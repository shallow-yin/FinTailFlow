# 运行指南

## 环境与数据

```bash
python -m pip install -e '.[dev]'
```

按[数据说明](../data/README.md)生成 `data/etf10_daily_returns.csv`。训练入口固定使用这份输入。完整训练使用 CUDA；精确实验环境见[来源记录](../results/published/provenance.json)。

## 单折训练

```bash
python scripts/train_fold.py 0 --dry-run
CUDA_VISIBLE_DEVICES=0 python scripts/train_fold.py 0 --smoke
CUDA_VISIBLE_DEVICES=0 python scripts/train_fold.py 0
```

fold 为 0–8。每次创建 `runs/independent/foldXX/<run-id>/`，依次执行 Market、情景缓存、Teacher、BC、on-policy BC、条件训练、独立回放和基线回测。完整折使用 2016 / 252 / 252 个交易日，smoke 使用小窗口和少量更新。

## 重载与 Mean128 评估

从终端输出获取 run 目录，替换下列占位符：

```bash
PYTHONPATH=src python scripts/evaluate_fold.py runs/independent/fold00/<run-id>
PYTHONPATH=src python scripts/evaluate_seeds.py runs/independent/fold00/<run-id> --modes mean128 --seeds 0,1,2,3,4
```

`evaluate_fold.py` 检查原始执行协议的逐日回放一致性；`evaluate_seeds.py` 在固定权重上评估 Mean128。两者执行选择器不同，结果应按各自口径解释。

## 首页结果复核

```bash
python scripts/summarize_results.py
```

此命令从仓库中的逐种子和逐折证据表重新计算首页均值，无需模型或 GPU。它不覆盖本地训练目录；新的实验结果应单独导出并标明协议版本。

## 模型与缓存

已发布九折产物可从 [v0.2.0 Release](https://github.com/shallow-yin/FinTailFlow/releases/tag/v0.2.0-independent-folds) 下载，文件说明见 [checkpoints](../checkpoints/README.md)。运行目录保持其原始相对路径，原始行情需自行准备。

```bash
PYTHONPATH=src python -m pytest tests
```
