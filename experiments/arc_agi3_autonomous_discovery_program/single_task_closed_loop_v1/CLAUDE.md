# 服务器 Agent 执行合同

开始前依次阅读：

1. 工作区 `EXPERIMENT_DESIGN_AND_HANDOFF_PRINCIPLES.zh.md`；
2. 本目录 `EXPERIMENT_PROTOCOL.zh.md`；
3. `config/experiment.json`；
4. 现有环境协议与测试。

`config/experiment.json` 是唯一机器科学事实源。不要在其他配置中复制或覆盖样本数、seed、
arms、指标、分母或决策规则。

同目录的 `rule_conditioned_predictor_baseline_v1/` 是较早的独立参考包，明确不属于本次 A/B
handoff；不要安装、运行或审计它。所有正式命令都从本目录顶层 `pyproject.toml` 进入。

## 任务

1. 验证具有真实 canonical topology variation 的环境 v2；
2. 实现事实账本、typed rule、verifier 和固定 scorer；
3. 分开实现协议 A reader 与协议 B tiny effect predictor；
4. 在 development 完成必要适配后冻结全部 binding；固定最终 epoch，不选择最好 seed；
5. 完成全部注册 arms/assays，并只运行一次 confirmation；
6. 按模板返回一个 Markdown，保留服务器原始工件。

协议 A、B 可以并行，但不得联合训练、互选 checkpoint 或把一边的 confirmation 用于修改
另一边。不要在本包实现未来协议 C。

## 不可自行改变的科学项

- 唯一研究问题与声明边界；
- A/B 协议隔离及各自唯一训练模块；
- canonical base root 定义、split 和 D4/twin/root-derived history/transition 实例分组；
- Reader 10 个训练见过 prompt（`1/1/4/4`）、4 个 History pairs 的有限 census 及“不作 held-out Reader
  泛化声明”的边界；
- Reader 只在 L1 初始与 L1 `INTERACT` 后调用；正式 episode 仅允许 9 个 train-set 签名，
  每个 learned arm cell 恰 2 次 call，L2/L3 禁止 Reader query；
- 所有 A arms 的 L1 必须先完成 informative red-switch probe，才允许直达 goal；
- public/private 输入边界与真实事实账本规则；
- typed rule schema 与 `UNKNOWN` 语义；
- arms、assays、模型 seed、动作预算和解码预算；
- 闭环 episode→root 配对、统计 n、固定分母和 root-first 分析，以及 Reader/确定性 assays
  不使用 root CI 的有限 census；
- confirmation 一次、无选择性重跑；
- 主指标、机制指标和结果解释边界。

任何会改变上述项目的情况都应登记为协议偏差，并在运行前停止确认；不得静默沿用 v1 名称。

## 可按服务器现实适配的工程项

- Python、CUDA、PyTorch、Transformers 和兼容加载 API；
- 单卡/多卡、容器、Slurm、缓存、输出路径和并行方式；
- attention backend、dtype，以及不改变注册 micro-batch、梯度累积和 full-table batching
  语义的等价分片/并行优化；
- 模型/encoder 的实际服务器路径；
- 日志、checkpoint 和大体积原始工件位置；
- 基础设施事故后，在同一 freeze 下只补齐缺失注册 cell 的原样恢复；
- 为 Reader query 增加独立进程 120 秒硬超时，并把 timeout 写成该 cell 的正式失败结果；
- 将参考 CLI 的内存缓冲改成按 cell 原子落盘，只要不改变请求、顺序登记、分母或 scorer。

所有实际 binding、适配、timeout 和 incident 写入服务器回传。不要把 clean Git、特定 GPU、
绝对缓存路径、完整模型文件哈希或框架内部 tensor 名称设为科学硬门，除非它们对应已说明的
身份或可比性风险。

## 必须 fail closed

- split/orbit/twin 泄漏或 canonical topology 重复被当独立 n；
- private/future/oracle 信息进入模型输入；
- prediction 污染事实账本或 belief；
- arm 间 checkpoint、预算、prompt、planner、scorer 不匹配；
- confirmation 参与选择或失败样本被移出分母；
- 无法把最终 row 绑定到 root、arm、seed、输入、checkpoint 和 trace。
- 无法由 trace 证明的 deterministic parser/planner 停止被写成正式性能行。

低准确率、恒猜、格式错误、超时、主比较不成立和其他负结果不是停止条件。完成注册分母后
如实报告。

正式运行前必须执行 `audit-reader-signatures`。相同 model-visible prompt 在 train、development、
confirmation 重复是已登记事实，不是 split 泄漏；把这些重复签名当独立 `n` 或宣称 held-out
Reader 泛化才是有效性错误。审计必须同时证明正式 episode 的全部 Reader call 都是 L1-only、
每 cell 2 次且属于 train 的 10-signature 集合；额外 Reader assay 每个 seed 查询 10 个唯一 prompt。

正式 A confirmation 必须先运行 `freeze-a`，再把该 manifest 交给 `run-a
--split confirmation --freeze-manifest ...`。不得复制 freeze 来绕过一次性 receipt。参考 CLI
里的 Transformers `max_time` 只是软停止；服务器 wrapper 的硬超时与原子恢复属于必需的环境层
适配，并须在回传中登记实现方式和 incidents。
