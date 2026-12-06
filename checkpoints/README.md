# 模型与缓存

从 [v0.2.0 Release](https://github.com/shallow-yin/FinTailFlow/releases/tag/v0.2.0-independent-folds) 下载 `fintailflow-independent-folds-v0.2.0.tar.gz`，在仓库根目录解压。

该包恢复 `runs/independent/foldXX/<run-id>/`，包括 Market、BC、条件 Flow、Gate A/B/C、scaler、配置和 manifest。C-pre 使用 NFT Flow + Gate B；加载时使用该折对应的显式 Gate B 文件。

二进制权重、缓存及行情文件不进入源码 Git。Release 资产校验记录保存在 [release_assets.json](../configs/release_assets.json)。
