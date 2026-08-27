# Protocol C 服务器 Agent 执行合同

开始前依次完整阅读：

1. 工作区 `EXPERIMENT_DESIGN_AND_HANDOFF_PRINCIPLES.zh.md`；
2. 本目录 `EXPERIMENT_PROTOCOL.zh.md`；
3. 本目录 `config/experiment.json`；
4. 相邻 A/B 包的正式协议和实际服务器回传；
5. C0 合同及其四件实际原始工件。

`config/experiment.json` 是唯一机器科学事实源。README、本文、runtime 路径文件和聊天记录都不能
覆盖其中的 roots、arms、seed、分母、预算、指标或判据。

## 任务

1. 验证 Protocol C config 与 fresh-root registry；
2. 从明确路径唯一绑定已完成的 A/B/C0 正式工件；
3. 完成服务器模型加载、硬 timeout、断点恢复和原子落盘适配；
4. 在第一次正式模型调用前写出 immutable freeze 与 `c_binding_id`；
5. 完整运行一次 confirmation，不按中间性能停止；
6. 对完整固定分母评分并填写唯一 server return。

不要等待额外性能预实验，也不要自行增加 arm、root 或 seed。

## 不可自行改变的科学项

- 唯一研究问题和 claim boundary；
- 64 个 fresh canonical roots及配置指定的 candidate stream 区间；
- canonical root/D4 orbit 与 A 全部 splits、C0 root 的隔离；
- Full Carry、Level Reset 恰好两个 arms；禁止改成四臂或 128 roots；
- canonical root 是唯一独立统计单位；twins、seeds、arms、levels 均嵌套在 root 内；
- Reader seed `s` 只配 predictor seed `s`；
- 两臂共享同一 L1 acquisition、Reader output、factual history 与 L2 起点；唯一处理变量只是是否
  保留 verified belief；
- 每 acquisition 只在首个真实 informative red-switch `INTERACT` 后调用 Reader 一次，L2/L3
  Reader calls 为 0；
- Full Carry 的 known-belief `INTERACT` rollout 必须调用 conditioned predictor；
- Level Reset 在 L2/L3 入口只把 belief 重置为 UNKNOWN；事实日志与其他控制输入保持相同，且
  predictor requests 必须为 0；
- public/private 防火墙、fact/prediction 分离和 one-real-action-then-replan；
- 384 acquisitions、768 trajectories、1536 L2/L3 level rows 的固定分母；
- action cap、decoding、semantic retry、fallback、seed 0→1→2 批次顺序、每个 seed 内精确平衡的
  first-arm 顺序，以及一次 confirmation；
- 主指标、`Level Reset - Full Carry` 配对差、root-first aggregation/bootstrap 与支持规则；
- confirmation 不参与选择，无 performance early stop，合法失败不移出分母。

任何必须改变上述内容的情况都应停止并登记为新协议或明确 protocol deviation；不得静默沿用 v1。

## 可按服务器现实适配的工程项

- Python/CUDA/PyTorch/Transformers/PEFT 的兼容版本与加载 API；
- 单卡、多卡、容器、Slurm、缓存、日志和输出路径；
- attention backend、dtype、批处理和不改变请求语义的并行；
- 独立进程 Reader 120 秒硬 query timeout 的具体 supervisor；每次 worker 启动都须在模型加载前后
  复核冻结的 adapter tree identity；
- 按 acquisition 与单 arm 阶段原子落盘、深度重放后断点恢复与 incident ledger；
- 不改变 public inputs、model state、action order、预算或 scorer 的性能优化。

只有实际达到至少 `0.99 × 120s` 的 query 才能记作模型 TIMEOUT；更早的 timeout 必须作为
infrastructure error 停止，不能进入固定性能分母。

记录实际环境与适配即可。不得仅因 clean Git、绝对路径、GPU 型号/数量、cache、attention backend
或框架内部 tensor 名称不同判定科学无效。

兼容 loader/API 的源码适配只能放在本 Protocol C 的 supervisor/adapter 层；不得修改已由 A freeze
和 B manifest 绑定的相邻 `single_task_closed_loop_v1/src/switchdoor_ab/`，否则上游 implementation
identity 不再闭合。

base model 身份是明确有效性风险，不属于可跳过的路径差异：引用 Hugging Face source 时必须使用
并实际解析 40/64 位 commit；本地目录必须以完整 tree SHA-256 作为 identity。另须提供 run output
之外的持久 `confirmation_lease_path`，供 CLI 原子声明唯一 confirmation，并在相邻 `.phases`
目录保留 1152 个逐 phase claims。该路径是服务器事前登记的外部唯一性边界；不得为规避已有 lease
改路径、删除 persistent claim，或复制 freeze 到另一输出目录。

## 上游 artifact binding

优先使用 `config/runtime.json` 中的明确路径；不得按 mtime、目录名或“看起来最新”挑选。

必须闭合：

- A：training manifest、confirmation freeze、receipt、raw rows、assays、score，三个
  Reader adapter tree identity、training receipts、base model identity 与 prompt identity；
- B：manifest、840 行 finite-table raw predictions，三个实际使用的 conditioned
  checkpoint SHA、seed、arm、semantic-space 和 training metadata；
- C0：`runtime_bindings.json`、`c0_composition_traces.jsonl`、`c0_summary.json`、
  `C0_SERVER_RETURN.zh.md` 携带同一 `c0_binding_id`，summary 状态为
  `C0_GO_TO_PROTOCOL_C_FREEZE`；重算
  `c0_binding_id=sha256(canonical_json(binding_payload))`，并从 payload/summary/traces 验证固定 root、
  run order、模型配对、prompt、routing self-tests、firewall 与真实 action receipt；
- C：协议/config/runner/scorer/root manifest/run schedule 与实际 checkpoint pairing。

文档或截图本身不是 A/B/C0 完成证据。任一链条不能唯一解析或 hash/seed/identity 不一致时，输出
`CONTRACT_INVALID`，不得重训或猜路径。

A/B server return 只作人工背景，不得自行加入严格的 `runtime.artifacts`；该对象恰好只接受示例的
12 个机器工件。C0 server return 属于登记的 C0 四件套，因此保留在 runtime。实际 dtype 由 loader
按服务器设备适配，并记录在每个 block 的 runtime receipt；不要填写代码未消费的 dtype 偏好。

## 运行与恢复

唯一正式命令链为：`switchdoor-c audit-c`；
`switchdoor-c freeze-c --runtime config/runtime.json --output artifacts/c_run`；
`switchdoor-c run-c --freeze artifacts/c_run/protocol_c_freeze.json --output artifacts/c_run`
（必要时追加 `--device ...`）；以及
`switchdoor-c score-c --freeze artifacts/c_run/protocol_c_freeze.json --output artifacts/c_run`。
不得用旧子命令或手工拼接 scorer 绕过这条链。

freeze 必须在第一次正式模型调用前原子完成，outcome 不能回写 freeze。所有 root、acquisition、
trajectory、score 和 receipt 必须携带相同 `c_binding_id`。

首次 `run-c` 在创建 confirmation lease/consumption 前，会依次加载三个 Reader seed 并验证
device、base、adapter、prompt、frozen/eval 与 dtype receipt，但不发送语义 query。若 preflight
失败，可在未消费 confirmation 的前提下修 loader/API 兼容层，然后用新的空目录重新 `freeze-c`；
不得覆盖旧 freeze。lease 创建后，源码适配不再属于同一 binding 下的恢复，必须停止并报告。

Reader 模型 query timeout、格式错、UNKNOWN，predictor 非法输出或 no-plan，以及 fallback、
NO_ACTION 和 action-cap 是正式结果，保留在分母。Reader worker 启动失败、predictor 运行时异常、
loader/OOM/进程崩溃、磁盘中断等基础设施事故写为 `INFRASTRUCTURE_INCOMPLETE`；只允许在同一
binding 下深度重放已有 acquisition/arm 阶段并补齐下一缺失阶段，不能覆盖已有阶段、增加 semantic
retry、换 checkpoint 或选择性重跑低分 block。

`CONTRACT_INVALID` incident 不得在同一 binding 下解释为已修复或继续 confirmation；修复原因后
创建新的空输出并重新 freeze。正式 score 前必须再次逐一核对 1152 组 local/external phase claims。

Reader loader/device 校验在 acquisition claim 前完成；query IPC send 紧前写 local intent 与 output 外
persistent claim。arm 同样先 claim 再执行。若 claim 已存在而对应 stage 不存在，说明调用是否完成
无法判定；必须停止为 `INFRASTRUCTURE_INCOMPLETE`，不得删除 claim 或自动重试。
stage 集合只能是 acquisition→arm 1→arm 2 的合法前缀，任何缺口都在下一次模型调用前 fail closed。
新 lease 对应的 `.phases/` 必须不存在或为空的真实目录，且不得与 run output 形成任一方向的包含；
这些检查在 lease/consumption 写入前完成。

无法用 trace 重放的 deterministic parser/planner 中断不是可伪造的模型 penalty row。lease 前的
兼容问题按上面的 query-free preflight 修复并重新 freeze；lease 后只能在源码与身份不变时恢复尚未
claim 的固定阶段，留下 incident，不得把改代码后的输出混入原 binding。

## 必须 fail closed

逐项执行 `config/experiment.json` 的 `validity_fail_closed`。特别检查：fresh root/D4 overlap、twins
不配对、seed/checkpoint 错配、private/oracle/future 输入泄漏、Full Carry 绕过 predictor、Level Reset
调用 predictor、prediction 更新事实或 belief、两臂 acquisition 不同、行缺失/重复/选择性重跑、
confirmation 后改变模型/prompt/预算/planner/scorer/analysis。

低分、低完成率、Reader 的登记模型结果、predictor 非法输出或 no-plan、Full Carry 不优于 Level
Reset，以及负或不确定主效应均不是有效性失败。predictor 运行时异常仍是基础设施未完成。完整
运行并如实报告。

正结果的总体只能写成：登记的、D4 平衡且通过 model-free 正 headroom 资格化的 fresh roots；不得
外推为全部 canonical-topology-v2 roots 上的无条件效应。

## 最终交付

保留并登记：`protocol_c_root_manifest.jsonl`、`protocol_c_freeze.json`、
`protocol_c_consumption.json`、`protocol_c_execution_receipt.json`、384 行
`protocol_c_acquisitions.jsonl`、768 行 `protocol_c_trajectories.jsonl`、384 个 `blocks/` receipts、
全部 `staging/` acquisition/arm phases、`protocol_c_score.json`、一次性
`protocol_c_confirmation_receipt.json`、外部 `.phases/` 的 1152 个 claims、logs/incidents（含 tree
SHA-256）和实际 runner/scorer 源码身份。完整评分时由
`score-c` 自动生成且不得人工覆盖
`PROTOCOL_C_SERVER_RETURN.zh.md`；模板是字段审查合同，也是评分前异常终止时的回传清单。所有
科学结果数值只来自 score；身份、路径、运行时与一次性证据来自 freeze 和 receipts，并以 canonical
JSON 原样嵌入 human return，不另建第二套计算，也不只返回截图。
