# J2b 执行合同

目标：零训练评分 J2a 六个冻结 checkpoint，判断同一个双门关闭 current 下
四个成功 MOVE token 是否可辨。

不可改变：

- 128 个 freeze 后生成的新 roots；
- 采样前固定且严格平衡的 direction×rule schedule；
- 同 support/current 的四个 oracle MOVE 分支；
- query-only 三 seed 为主、history 三 seed 为次；
- centered four-MOVE root-macro R²、collapsed/opposite/assignment 控制；
- root bootstrap、全模型报告、无性能硬门；
- 不训练、不选 seed、不用 confirmation 估 residual scale。

可按环境适配：

- Python/PyTorch 兼容版本；
- CPU/GPU、batch size、缓存和路径；
- 不改变模型输入、输出或评分的推理优化。

运行失败时可以修复工程接口；若必须改变科学项，应另建协议，不能静默沿用
J2b 名称。

