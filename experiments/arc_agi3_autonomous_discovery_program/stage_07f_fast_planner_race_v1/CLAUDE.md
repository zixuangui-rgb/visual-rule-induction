# Stage 7F 服务器执行任务

请完整执行这个低成本 planner race，并只返回 aggregate-only `development_report.json`。先阅读
`EXPERIMENT_PROTOCOL.zh.md` 与 `SERVER_RUNTIME_ADAPTER.zh.md`；
`src/switchdoor_stage7f/data/experiment.json` 是唯一机器科学事实源。

## 开始前处理 Stage 7B / Stage 7P

先请求旧 Stage 7B 与 Stage 7P 作业在最近的安全原子边界停止，不删除已有服务器产物。记录停止位置、
作业状态和已经生成/暴露的 Stage 7P root manifests。部分 scores、traces、diagnostics 和排名只能标记为
`diagnostic_only`，不得进入 Stage 7F 的选择或结论。

必须把 Stage 7P selection root manifest 加入排除集；如果 confirmation root manifest 已存在，也必须
一并加入。不要为了满足路径示例而伪造不存在的产物。

## 不可改变的科学项

- 不训练或更新任何参数；只使用 model manifest 中冻结的 `c0 + mean4` stack。
- 在任何 Stage 7F 模型调用前，一次性构造 exclusion、8+16 root plan、128 snapshots 和 population
  commitment。不得先看 F0/F1 再改变 confirmation roots。
- F0 必须完整运行 1,152 rows；每个 family 按登记顺序锁一个 winner。
- F1 必须完整运行 112 rows；top 2 只能从五个 challengers 中选，anchors 不合资格。
- F2 必须完整运行 96 rows；只运行 H3 与 locked top 2，H3 允许获胜。
- exact costs、oracle plan/future state 不能进入 planner 或 adapter；predicted latent 不能进入 real
  history。
- method 集合、seed、logical node budget、block order、guard、action cap、action-0 fallback、固定分母、
  root-first 聚合、bootstrap 和结果状态不得改变。
- 不按部分性能提前停止，不按错题换 root/方法，不挑选重复运行中的最好结果。

改变上述任一项会改变科学问题。必须停止正常 score，记录 scientific deviation，不能静默适配。

## 可以适配并记录的工程项

Python/CUDA/PyTorch 版本、checkpoint/cache/output 路径、单卡/多卡、Slurm/容器、worker 数、batch 与
microbatch、不同 blocks 的并行和断点恢复均可按服务器现实适配。cache/batching 必须保持 planner 可见
信息、逻辑 node 计数、动作与结果不变。

Git 是否 clean、绝对路径、GPU 型号和单卡部署都不是科学启动门。真正的启动门只有身份、排除、样本
承诺、信息隔离、预算、固定分母和 replay 完整性。

## 执行职责

实现 `SERVER_RUNTIME_ADAPTER.zh.md` 中的 `FastRuntimeAdapter`。adapter 只加载冻结 stack、编码真实
RGB、执行一个 P0 edge、读取四个 V-cost 值、计算 online normalized error；不能接收 method、exact
label、oracle plan 或选择动作。

服务器 driver 必须使用 core：

- F0：`FastScreenRunner.iter_registered_batches()`，流式写出每个 snapshot 的九条 rows 和 compute；
- F1/F2：`EpisodeRunner.iter_registered_traces()`，按 roster 完整执行并流式写 JSONL；
- F0/F1/F2 的 artifact lock 与 F2 exact replay/aggregate report 使用 CLI。

断点恢复可以按 `snapshot_id` 或 `row_id` 恢复，但最终每个登记 identity 必须恰好一条，不能重跑选优。
规划前模型输出失败按 action 0 留在固定分母；真实动作后的 online feedback 输出失败不追溯改动作，
必须记录 `feedback_output_failure`、不更新状态并进入 incident 汇总。`InfrastructureError`、进程中断、
artifact 错绑或 denominator 不全不得进入正常 report。

## 交付

服务器私有保存 root plan、snapshot manifest、rosters、screen rows、raw traces、RGB/latent/action、逐
root/row 结果、checkpoints 和日志。最后只返回：

```text
development_report.json
```

报告必须由 `switchdoor-stage7f score-f2` 从完整 F2 traces exact replay 生成。不要用截图、手工表格、
本地测试或 readiness 代替。报告中的 `formal_model_result=false` 是正确的：它是 development planner
选择，不是 formal model superiority 结果。
