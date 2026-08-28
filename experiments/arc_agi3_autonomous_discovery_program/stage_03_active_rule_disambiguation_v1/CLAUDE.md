# Stage 3 服务器 Agent 执行合同

开始前完整阅读：

1. 工作区 `EXPERIMENT_DESIGN_AND_HANDOFF_PRINCIPLES.zh.md`；
2. 本目录 `EXPERIMENT_PROTOCOL.zh.md`；
3. `config/experiment.json`；
4. `CAPSULE_CONTRACT.zh.md`；
5. Experiment B 的实际 manifest、raw finite-table census 与 checkpoint 工件。

`config/experiment.json` 是唯一机器科学事实源。不要根据 README、聊天或运行便利改变其中的 population、
arms、随机化、预算、分母、指标或判据。

## 任务

依次运行 `audit → freeze → run → score`。只需适配真实服务器路径、依赖、设备和调度；无需训练新模型、
运行 Reader、增加 arm、扩大 roots 或做性能预实验。完整运行后只转达自动生成的 capsule JSON 与 SHA。

## 不可改变的科学项

- 恰好 32 个登记 Stage 3 roots、两 mapping twins、三 predictor seeds、两个 arms；
- source lineage 与新 composite root ID 的区分以及 D4 精确平衡；
- active 初始 two-rule set、同状态双假设 query、on-path real probe、real-only belief update；
- reactive commit 的 seed 内精确平衡、mapping twins 共享 commit、真实矛盾后纠正并 carry 到 L3；
- 两臂共享物理、checkpoint、parser、verifier、router、fallback、cap 和 scorer；
- 192 blocks、384 trajectories、1152 level rows；
- 所有 probe、错误动作、恢复和失败 penalty 都进入完整 episode 主成本；
- `reactive - active`、root-first aggregation、10,000-draw bootstrap 和支持规则；
- 不按结果停止、换 root、改 commit、重跑低分 cell 或增加 post-hoc subgroup；
- raw transition 深度重放和服务器有限回传边界。

上述任一项必须改变时，停止并报告 protocol deviation，不得静默沿用 v1。

## 允许适配的工程项

- Python/PyTorch/CUDA 兼容版本、checkpoint loader API；
- CPU、单卡、多卡、容器、Slurm、缓存和日志位置；
- 不改变请求语义的 batch/cache/并行和性能优化；
- block 原子落盘与确定性缺失 block 恢复；
- 输出目录和外部 one-run lease 的实际路径。

不要把 clean Git、某个绝对路径、GPU 型号、单卡、离线 cache 或框架内部 tensor 名称设为启动硬门。
必须记录真实 source revision 和科学 implementation SHA；如需修改核心科学实现，应重新 freeze，不能把
不同实现混在同一 binding。

## 失败与恢复

predictor invalid/no-plan 是模型结果，走登记 fallback 并保留 row。predictor runtime exception、OOM、
进程崩溃或文件缺失是基础设施未完成，不得伪造 row。由于 predictor 冻结且确定，恢复时可深度验证
已有完整 block，并只补齐缺失 block；已有 block 内容不同必须 fail closed。

任何 private mapping/oracle/future 泄漏、prediction 写入 factual belief、checkpoint 错配、分母缺失/
重复、选择性重跑或 scorer 变化都应标记 `CONTRACT_INVALID`，不得继续解释性能。

## 最终交付与回传

服务器保留 freeze、root manifest、192 block files、384 trajectories、execution receipt、score、essential
artifact manifest、capsule、lease 和 logs。不得回传 raw rows、RGB、traces、checkpoint 或绝对路径。

只原样转达：

1. `stage3_decision_capsule.json` 完整 canonical JSON；
2. CLI 报告的 capsule SHA-256。

不要人工摘抄指标，不要另写第二份结果 Markdown，不要把 capsule 称为本地独立复算。
