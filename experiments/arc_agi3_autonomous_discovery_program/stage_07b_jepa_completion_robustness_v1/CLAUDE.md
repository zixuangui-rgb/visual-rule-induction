# 给服务器 Claude Code 的执行合同

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md`、`config/experiment.json`、
`SERVER_RUNTIME_ADAPTER.zh.md` 和 `RESULT_CAPSULE.zh.md`。你是有权适配服务器环境的执行合作者，
但不能依据中间性能改变科学设计。

## 不可改变的科学项

- 必须由实际 Stage 7 config/freeze/score/capsule/execution source receipt/confirmation/history/
  selection/registry 重建上游，不接受手填 result state 或 digest。
- 三条 Stage 7 base family 全部保留；每条 base 使用 `s0` 加三个登记新 seed，九个新任务只改变
  V-cost order seed。
- 同一 base 的新 heads 复用一个 Stage 7 auxiliary P-cont producer 和同一 materialization；不按表现
  重训、替换或丢弃 head。
- 保留 `single/mean4 x h1/depth_le_2` 四格和一个 checkpoint-identical
  `mean4_d2_wrong` control。
- mean4 必须在每个 node 上先等权平均四个 finite scalar costs，再做 depth min；depth<=2 必须全宽
  5+25；guard 只作用真实首动作；只执行一个真实动作后重新读取 RGB 和编码。
- 128 fresh roots、2 mappings、3 bases、每 block 11 行、合计 8448 first-final rows；唯一独立单位是
  root。
- roots 只能在 model lock 后物化；exclusion 必须同时包含 Stage 7 historical union 与 Stage 7
  confirmation roots。
- 必须先由当前 core/config 字节生成 `core-source-manifest`，再把同一 manifest 传给 `model-lock`；
  `source_revision` 只能由 manifest 自动派生，禁止手填。Manifest 发布后受保护源码漂移时，必须废弃
  旧 model lock/roots 并重新开始该链。
- true/wrong 使用同一模型 stack；wrong rule 同时进入 P0 和四个 V-cost heads。
- predicted latent、exact candidate successor 与 private diagnostic 不能进入真实 observation history 或
  controller。
- root-first endpoint、10,000 次配对 bootstrap、CI、qualification、固定分母与结果状态不得改变；
  不做 performance early stop。

## First-final ledger 是硬边界

在任何正式模型调用前，先生成完整 claims 并初始化 create-once ledger。每一行只能由
`run-claimed-trace` 执行：CLI 先持久化唯一 `ACQUIRED`，再调用 runner，最后原子封存 raw trace、
receipt 和 `FINALIZED`。禁止 runner 在 acquisition 前预计算，禁止直接调用正式模型绕开 ledger，禁止
覆盖、重发 lease 或第二次计算同一 row。

不同 block 可以并行，同一 block 的 acquisition 必须遵循冻结 `order_within_block=0..10`。当前没有
step-level durable resume；acquisition 后任意崩溃都会留下不可恢复 lease，并使本轮固定分母无效。
不要尝试“从 claim 恢复”或另建 ledger 挑选更好的结果；应生成
`SERVER_EXECUTION_INTERRUPTED` invalid capsule。正式运行前用与正式 roots 无关的合成 fixture 做完整
runner、模型加载、设备与写盘预检。

## 模型输出、合同错误与基础设施错误

只把以下真实模型输出值失败写为 action-0 fallback 并保留在分母：

- V-JEPA 输出不是 Tensor、shape 不是 `[1,576,768]`、不是浮点或含 NaN/Inf；
- P0/V-cost 输出缺失、shape 错误、不是浮点或含 NaN/Inf。

下列情况不能伪装成 fallback：checkpoint/source/state/schema/interface identity 不符；V-JEPA 登记源码
commit 或 `app/vjepa_2_1/models` subtree/class source 不符；trace/receipt 字段错；RGB、action、terminal、
guard、cap 或 exact transition 无法重放；claim/ledger/分母错绑。这些是 validity failure，必须 fail
closed。OOM、CUDA/PyTorch/设备/文件系统/进程运行异常是 infrastructure interruption；在正式
acquisition 后发生时，本轮同样不能重算。

## 可以适配并记录的工程项

- Python/CUDA/PyTorch 兼容版本；
- 单卡、多卡、Slurm、容器、batch、microbatch、accumulation 和并行调度；
- checkpoint、cache、private/state/return artifact 的服务器路径；
- `module:factory` 模型 runtime adapter 与 runner adapter 的框架接线；
- 不改变输入、模型状态、排序、first-final 语义、分母和 score 的性能优化。

不要求整个仓库 clean、特定 GPU、单卡、离线缓存或固定绝对路径。但 V-JEPA 的登记模型源码 subtree
以及 canonical factory 实际导入的 checkout 内 Python 文件必须与登记 commit 一致，因为 core 要从
这些源码重建唯一可执行 encoder。环境变化只要不改变科学比较即可
适配并记录；若改变科学项，记录为 scientific deviation 并停止正常结果链。

## Core、适配器与唯一正式入口

exact environment、physics、render、BFS、root reconstruction、planner rerun、guard rerun、scoring 和
diagnostic 由包内 core 拥有；不存在 environment adapter。正式模型 runtime adapter 只在一次性子进程
中运行：它可在子进程内返回实际 V-JEPA/P0/V-cost `nn.Module`，但进程边界只允许 CPU tensor state、
checkpoint/source 路径、文件 digest 与目标 `formal_core_device` 数据进入 core。Adapter 的 class、
forward、hook 或全局状态不得进入正式计算。Core 把数据视为不可信，重算 identity，并只执行由登记
factory 重建、strict-load 后的 canonical modules。

Runner adapter 是另一个 factory，返回 `callable(row_id) -> raw trace Mapping`，只负责 ledger 已
`ACQUIRED` 的一行真实闭环；其结果随后由 core exact replay。详细接口见
`SERVER_RUNTIME_ADAPTER.zh.md`。

正常结果唯一正式入口是 `formal-evaluate`。它必须消费与 model lock 相同的 core source manifest，并在
同一 formal core 进程、同一内存链内依次完成 execution audit、score、private diagnostic、formal run
receipt 与 result capsule。目标 output directory 开始前必须不存在；完整链在临时目录成功并再次校验
source/model/materialization 后才原子发布。不得运行或自行恢复旧的 standalone
`execution-audit`、`score`、`diagnose`、`incomplete-diagnostic` 或正常 `capsule` 流程。

`validate-score`、`validate-diagnostic` 与 `validate-capsule` 只用于检查结构、digest 和内部交叉绑定；
它们不能给外部构造的 artifact 授予正式性。Normal capsule 必须来自同一次 `formal-evaluate` 原子目录。

## 必须留在服务器的完整产物

- 实际 Stage 7 source artifacts、derived checkpoint registry 与 upstream binding；
- core source manifest、九任务 roster、完整 Stage 7-format receipts 与 model roster lock；
- historical exclusion union、post-lock fresh-root manifest 与 8448-row roster；
- first-final claims、SQLite ledger、25344-event snapshot/journal、raw traces、finalization receipts；
- 同一次原子包内的 exact replay episodes、execution audit、formal score、formal run receipt；
- diagnostic summary；core diagnostic producer 完成时的 private diagnostic rows 与 core runner receipt
  （即使模型输出失败使 summary 为 `INCOMPLETE`）；诊断基础设施失败时不产生这两项；
- 环境摘要、incident/deviation 计数和最终 bounded capsule。模型 materialization tensor bundle 只存在于
  临时目录，正常发布前删除。

只有通过结构验证的 normal 或 invalid `result_capsule.json` 可以转达；normal 必须来自
`formal-evaluate` 原子包。Capsule 内登记的 bounded `formal_run_receipt` 是允许回传的 capsule 字段；除此
之外不得发送 core source manifest、roots、orbit identity、RGB、actions、latents、trajectories、
ledger/journal、独立 formal receipt 文件或其他 receipts、diagnostic rows、checkpoint、服务器路径、
bootstrap draws 或日志。低分、点估计不为正、CI 跨零、某 head 弱、wrong rule 不降均是有效结果，
不得省略。Qualification 中 primary、cost saving 与 rule completion 各自都要求 estimate 与 CI lower
严格大于零，不能只看 CI 或只看点估计。
