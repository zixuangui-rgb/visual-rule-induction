# Run artifacts placeholder

这个目录只保留说明文件。编排器实际把两个阶段分开：

```text
runs/preparation/<preparation_signature>/
runs/formal/<release_signature>/
```

Preparation signature 绑定 protocol、服务器 overlay 与科学输入；它不是 formal
release signature。Formal signature 只在 prepared manifests、模型资产
manifest、Processor interface、LoRA target lock、实际科学源码与服务器
adapter/helper 源文件、稳定 environment lock、最大 history compatibility
report、gate evidence 和 preparation-phase binding 一起冻结后形成。Git
commit/dirty 状态若可得，只作为 run 审计元数据。

标准执行器是
`switchdoor_mvp.reference_adapter:build_handlers`，覆盖全部 12 个 stage。
服务器应把 Slurm/容器放在命令外层；若确需环境 wrapper，其入口和所有 helper
源码必须与参考 adapter 一起进入 release signature。不得在 wrapper 中复制或
改写 gate、scorer、selector、样本和运行顺序。

Formal CLI 先重验 release、当前 checkout 和 adapter/helper 的绝对路径/hash，
之后才 import adapter。最终报告也不从目录名猜 preparation 来源，而是根据
release 签名的 phase binding 回到原 preparation root，重验 receipts 和
`FREEZE_RELEASE` 对当前 release lock 的绑定。

每个 run 至少保存：

- environment/model/protocol locks；
- stage receipts；
- raw requests 和 raw responses；
- parsed predictions；
- frozen 与全部 LoRA seed 指标；
- adapters 与选择证据；
- private-probe 和 rule-use 结果；
- group-level bootstrap；
- deviations、blockers 和最终报告。

不得覆盖 completed stage。恢复只允许在 release signature、completed-stage
receipt、state snapshot 和 artifact hashes 完全匹配时进行。当前不支持
optimizer step 级 resume；允许恢复的未完成训练 stage 必须先审计式归档
blocker，再从 step 0 写入新 attempt，旧 partial artifacts 不删除。Raw
failures、parse errors、OOM 和 timeout 也不能删除。

若只发生“唯一 next-stage state snapshot 已提交、receipt 尚未提交”的事务
窗口崩溃，显式 `--resume` 会把 orphan state 内容寻址归档到
`crash_recovery/`，恢复最后一个 receipted state 后重跑。任何其他 snapshot
分歧仍 fail closed；该机制不解除 validity/gate blocker。

不要提交模型权重、服务器 secret、`server.local.json` 或大体积运行结果到 Git。
运行和恢复合同见 `../docs/05_SERVER_HANDOFF_AND_RUNBOOK.zh.md` 与
`../docs/06_CHANGE_CONTROL_AND_RECOVERY.zh.md`；标准 12 阶段实现说明见
`../docs/10_REFERENCE_ADAPTER.zh.md`。

开发机没有产生真实 Qwen formal run；本目录中的占位文件不代表 Stage A、
G5、Stage B 或 final 已执行。
