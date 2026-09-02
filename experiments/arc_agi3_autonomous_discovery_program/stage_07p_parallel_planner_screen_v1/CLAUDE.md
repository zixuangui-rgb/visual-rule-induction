# Stage 7P 服务器执行任务

你的任务是在真实服务器环境中接通冻结模型，完整执行 S0/S1/S2，并只产出一个可转达的
aggregate-only result capsule。先读 `EXPERIMENT_PROTOCOL.zh.md`、`SERVER_RUNTIME_ADAPTER.zh.md`、
`RESULT_CAPSULE.zh.md`；`src/switchdoor_stage7p/data/experiment.json` 是唯一机器科学事实源。

## 不可改变的科学项

- 不得训练或更新任何组件；V-JEPA、P0、四个 V-cost heads、typed oracle rule、guard 和环境全部冻结。
- S0 与 S1 必须使用同一批 64 个 selection roots；它们是同一 development selection split，不能称为
  两次独立验证。
- 必须先完成 S0 family shortlist，再完整执行 S1 七臂 896 rows；即使所有 challenger 为负，也按
  登记顺序锁定一个 winner。
- selection lock 前不得生成 S2。S2 必须使用 96 个 fresh roots，完整执行 2 mappings × 3 bases ×
  3 methods 的 1,728 rows。
- S2 root RNG 只能使用 selection lock 内由稳定科学结果派生的 sampling commitment；完整 lock hash
  只作 provenance 绑定。不得让 raw-trace hash、wall time 或其他运维字段影响 S2 抽样。
- 唯一独立单位是 root。mapping、base、level、decision 和 planner seed 都是 root 内嵌套重复。
- 唯一主对比是 locked selected challenger minus `exhaustive_h3_mean4` completion；
  `legacy_d2_mean4` 只是参考。
- exact labels、oracle shortest path 和 future state 不得进入 planner 或 adapter；预测 latent 不得进入真实
  history。
- node budget、seed、method set、block order、action cap、fallback、固定分母、root-first score、bootstrap
  和结果状态不得改变。
- 不做 performance early stop，不按中间分数换方法、换 roots、换 base、重跑失败 row 或增加未登记
  follow-up。

改变以上任何一项都会改变实验问题，必须停止正常链并记录 scientific deviation，不能静默适配。

## 可以根据服务器适配并记录的工程项

- Python、CUDA、PyTorch 和兼容加载 API；
- 单卡/多卡、Slurm、容器、worker、batch、microbatch 和调度；
- checkpoint、cache、private output 和 aggregate output 的服务器路径；
- 不改变每个 planner 可见信息与逻辑 node 计数的物理缓存和批处理；
- 服务器自有的 `RuntimeAdapter`、S0 driver、full-roster driver 和 compute-ledger 汇总代码。

`config/runtime.example.json` 只是环境示例，不是科学事实源。记录实际适配即可；不得因为 GPU 型号、
绝对路径或 Git 不 clean 而改变科学设计。

## 必须使用的 core 边界

真实模型 adapter 只能实现：加载指定 frozen mean4 stack、编码 RGB、评估登记 action prefix、在真实
next latent 上读取四个 V-cost members。adapter 不接收 planner method、private label 或 oracle plan，
也不选择动作。

`EpisodeRunner` 必须保有环境、RGB renderer、planner、seed/budget、common real-history guard、在线状态、
action-0 fallback、真实 action execution 和 raw receipt。不要在 adapter 中重写这些逻辑。

CLI 不加载真实模型。你必须按 `SERVER_RUNTIME_ADAPTER.zh.md` 实现 adapter/driver：S0 用 core
`OfflineScreenRunner.iter_registered_batches` 单次遍历并分别汇总完整 screen rows 与 2,048 个 shared-node
receipts；S1/S2 用 core `EpisodeRunner.iter_registered_traces` 生成完整 roster traces。不要分别运行两遍 S0
来生成 rows/receipts；断点恢复单 snapshot 时必须调用 `run_snapshot_batch`。所有登记 identity 恰好一次，
产物都是 strict JSON array。

S0 receipt 必须留在服务器。它不得包含 world state 或 exact action costs；也不得删改 node registry 后仅
重算 hash。`build-shortlist` 以及后续唯一 formal lineage 都会从完整 receipts 重新运行登记 planners，核对
每个 screen row 后才接受 shortlist。

## 运行与交付

按 `SERVER_RUNTIME_ADAPTER.zh.md` 的命令顺序执行。所有 `--output` 是 create-once；用新的工作目录，
不要覆盖或挑选已有产物。模型输出失败按 core 合同保留在固定分母；InfrastructureError、身份/分母/
replay/split 错误必须停止正常 score。

roots、snapshots、screen rows、S0 receipts、rosters、raw traces、replayed outcomes、RGB、latents、actions、
逐 root/row 数据、checkpoint、score 和日志必须留在服务器。最后只交付：

```text
result_capsule.json
```

交付前必须用同一次 `score.json` 运行 capsule validation。不得以截图、手工摘要、本地 smoke、readiness
或部分 selection 指标代替 capsule；不得把代码通过写成模型性能结论。
