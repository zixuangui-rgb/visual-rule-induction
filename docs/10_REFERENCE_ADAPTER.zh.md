# 12 阶段参考 Adapter

## 1. 为什么仓库内必须有这层代码

`run-phase` 的编排器只负责顺序、receipt、不可覆盖和恢复边界。若把每个 stage
的实际内容都留给服务器临时编写，就会出现一个科学风险：服务器上的 Claude
Code 可能无意中改变 gate、分母、scorer、checkpoint 选择或 final 条件。

因此，本实验提供：

```text
switchdoor_mvp.reference_adapter:build_handlers
```

它覆盖协议冻结的全部 12 个 stage。服务器 Claude Code 只需要：

1. 填写 `config/server.local.json` 的真实绝对路径和 GPU 环境；
2. 安装与服务器 CUDA/driver 兼容的 Torch、Transformers、PEFT 等依赖；
3. 如果集群使用 Slurm，在 `sbatch` 分配的单节点任务内启动同一命令；
4. 根据真实环境修复实现 bug，但不得替换 adapter 内的科学决策。

标准 `scheduler.kind=none` 表示当前 Python 进程已处于非 Slurm 的可用计算
节点/容器中，可以直接执行。参考 adapter 不会自行提交 Slurm 作业；
`scheduler.kind=slurm` 时必须现场检测到外层分配提供的 `SLURM_JOB_ID`，否则
fail closed。进入 allocation 后仍保留 `kind=slurm`，不能为了通过检查改成
`none`；这样服务器配置 hash 与真实调度环境一致。

## 2. 真实执行能力

| Stage | 参考 adapter 的实际动作 |
|---|---|
| `STATIC_CHECKS` | `compileall`、完整 `unittest`、所有 shell 语法检查 |
| `SERVER_PREFLIGHT` | 依赖、CUDA、BF16、GPU、路径、磁盘和离线策略原始报告；另生成供正式阶段复核的稳定环境锁 |
| `MODEL_COMPATIBILITY` | 先复核 preflight environment lock；建立精确模型资产、Processor 接口和 LoRA target 锁；用协议上限的 9 帧/8 动作执行 BF16 generation，并核对 `image_grid_thw` 确实对应全部 9 帧；分别 smoke hard-switch off 与 thinking闭合后有限答案；独立子解释器中做一次性、无 optimizer 的 LoRA 注入检查，子进程退出后重哈希模型资产才继续 |
| `PREPARE_DATA` | 生成完整 116 group / 464 episode / 32 fixture 数据，或严格复核并复用唯一相同 release |
| `G0_G2` | 重新审计执行器、可辨识性、split、泄漏和 prepared tree |
| `G3_G4` | 再复核 environment lock 和模型资产；thinking-off G3/G3T 与 thinking-on G4；在评分前证明 backend 是协议指定 model id/revision、无 adapter、无可训练参数和 LoRA tensor 的干净 Hugging Face base，再由冻结 scorer 生成 attestation |
| `FREEZE_RELEASE` | freeze 前第三次复核 environment lock 和模型资产，再绑定实际 checkout 的全部执行源码、显式声明的 adapter/helper、稳定环境锁、compatibility report、准备阶段 receipt 路径与 hash、仓内 provenance 决策记录、gate evidence、prepared tree、模型/Processor/target locks |
| `STAGE_A_FROZEN` | 干净 base、thinking-off/on 双六条件与 private probes；frozen-off rule-use 原始输出与评分 |
| `G5` | non-thinking 固定 4 个完整 group、16 条、最多 200 step；重新计算训练顺序、optimizer、每个 checkpoint 的 training state 和完整评估日程，再做内存与干净重载双重验证 |
| `STAGE_B_LORA` | 三个 seed 各自从干净 base 进行 non-thinking 训练/dev；逐 seed重新计算数据顺序、optimizer、checkpoint state 和 selector |
| `FINAL_EVALUATION` | 三 seed non-thinking 六条件、private probes、rule-use、相对 frozen-off 的组级 bootstrap 与决策 |
| `REPORT` | 从 release 内的 preparation-phase binding 定位准备阶段，复核其全部 receipts 以及 `FREEZE_RELEASE` receipt 对当前 release lock 的绑定，再合并 preparation/formal 证据并生成 JSON 与中文 Markdown 报告 |

这些能力不等于已经在本机运行真实 Qwen。本仓库没有替服务器选择 CUDA wheel，
也没有在开发机下载模型或伪造 H800 结果。任何真实模型 stage 仍必须通过目标
服务器上的现场 gates。

`DefaultRuntime` 的 preflight 和 compatibility 也不冒充吞吐 benchmark。
compatibility 通过后，operator 可以在不读取 final 的前提下，用最大 9 帧的
frozen RGB inference 连续运行 20 次并保存原始计时，记为 `T20`。Stage A
receipt 之前禁止额外运行任何 LoRA optimizer benchmark；训练计时 `T50` 只能
从 Stage A 完成以后、正式 G5 同一配方的前 50 个 optimizer step 取得，不能
另跑一组、改 batch/attention/gradient checkpointing，或把兼容性 smoke 当成
`T20`/`T50`。

## 3. 标准命令

先查看当前 CLI 帮助，因为命令行是唯一执行合同：

以下命令假定已按 runbook 设置
`export PYTHON_BIN=/absolute/path/to/server/python`：

```bash
"$PYTHON_BIN" -m switchdoor_mvp run-phase --help
```

在服务器配置完成后，准备阶段的 adapter 参数为：

```text
--adapter switchdoor_mvp.reference_adapter:build_handlers
```

正式阶段必须继续使用同一个 module/function 和准备阶段冻结出的
`release_lock.json`。CLI 在导入 adapter、执行其中任何顶层代码之前，会先解析
其源文件位置，并核对当前 checkout 的完整执行源文件标签集合、规范化绝对路径
和 SHA-256。这里不只检查 adapter：`config/`、`prompts/`、`scripts/`、
`src/switchdoor_mvp/`、`pyproject.toml` 和所有声明的 adapter/helper 都在
比较范围内。准备后只要修改、增删、移动或换 checkout，正式阶段都会拒绝。

如果自定义 adapter 还导入仓库清单之外的本地 helper，必须在 preparation 和
formal 两次命令中都为每个文件重复传入：

```text
--adapter-source /absolute/path/to/helper.py
```

主 adapter 源文件会自动加入；helper 不得依赖“运行时恰好能 import 到”而省略。
不同源文件的 basename 必须唯一，因为 release 用
`server_adapter/<basename>` 标识它们。

推荐顺序是：

```bash
# 1. preparation：运行到 FREEZE_RELEASE
"$PYTHON_BIN" -m switchdoor_mvp \
  --protocol config/protocol.json \
  --server config/server.local.json \
  run-phase \
  --phase preparation \
  --adapter switchdoor_mvp.reference_adapter:build_handlers \
  --auto

# 2. 从 preparation 输出中取得唯一 release_lock.json
# 3. formal：从 STAGE_A 运行到 REPORT
"$PYTHON_BIN" -m switchdoor_mvp \
  --protocol config/protocol.json \
  --server config/server.local.json \
  run-phase \
  --phase formal \
  --release-lock /absolute/path/to/release_lock.json \
  --adapter switchdoor_mvp.reference_adapter:build_handlers \
  --auto
```

具体参数名必须以 `--help` 为准；服务器 Claude Code 应先核对再运行，不能只
复制本文而忽略当前 checkout。

## 4. 失败与恢复

每次 stage 调用都写入新的 `attempt-0001`、`attempt-0002` 等目录。失败的
partial artifact 不删除、不覆盖。只有完整 stage receipt 才构成恢复边界；
训练中断不支持 optimizer step resume，受控解除 blocker 后必须从干净 base、
同 seed、同顺序的 step 0 开始一个新 attempt。

正式模型请求没有自动 retry。OOM、timeout、backend error 或缺失输出都会保存
为 blocker/失败证据。模型 stage 的运行时异常可以在检查证据、按变更控制解除
blocker 后，以新 attempt 从该 stage 的干净起点重跑；`StageBlocked` 表示的
gate/科学合同失败不是这种可恢复运行故障。不允许通过减少样本、跳过 control、
换 checkpoint 或人工补答案继续。

还有一种更窄的可恢复崩溃：stage 的 shared-state snapshot 已原子写完，但进程
在 receipt 写入前退出。显式 `--resume` 时，编排器只接受“唯一下一 stage 的
一个孤儿 snapshot”这一种形状；它会把孤儿 snapshot 和 active shared state
移入内容寻址的 `crash_recovery/` 档案，恢复最后一个已有 receipt 的状态，再
重跑该 stage。多余 snapshot、缺失已完成 snapshot 或无法唯一解释的状态仍然
fail closed。

## 5. 环境 hook 的边界

`RuntimeHooks` 是为了测试和服务器兼容层而存在。默认 `DefaultRuntime` 执行
真实 Hugging Face/PyTorch 流程。测试可以注入 fake backend，以证明数据选择、
G3/G3T/G4 scorer、Stage A/G5/Stage B/final/report 与全部 receipt/state 交接，
而不加载 Qwen。Fake runtime 只能证明函数签名和科学路由闭合，不能替代目标
服务器上的模型资产、Processor、CUDA、BF16、generation 和训练 gates。任何
注入 fake `RuntimeHooks` 的 release 都会写入 `test_only/runtime_marker.json`；
正式 CLI 会在导入 adapter 前拒绝这种 release，不能把测试闭环冒充正式结果。

preflight 同时保存两层环境证据：

- 原始 `server_preflight.json` 保留 GPU UUID、logical/physical index、
  `nvidia-smi` 和磁盘等现场信息，供审计与排障；
- `environment_lock.json` 刻意去掉节点身份、UUID、GPU index 和动态容量，
  只绑定 Python/关键包、Torch/CUDA/cuDNN/driver、BF16、GPU 数量及
  name/显存/compute capability，以及冻结的 runtime 配置。

因此 formal 可以落到另一台能力等价的同型号 Slurm 节点，不要求保持同一
allocation；但包版本、driver、GPU 能力或运行配置发生变化会在任何正式模型
stage 前阻断，不能静默混用环境。

环境 hook 可以负责：

- 加载精确 revision；
- 放置到指定单卡；
- 运行一次 generation/forward；
- 执行已经固定参数的训练 kernel；
- 回收 GPU 内存。

它不能负责或覆盖：

- split、样本选择和分母；
- gate 阈值与 PASS；
- gold join 与 private probe scorer；
- G5 判据；
- dev checkpoint selector；
- final 六条件；
- bootstrap 和最终结论。

如果服务器确实需要修改这些科学逻辑，必须新建协议版本并重新审批，而不是把
修改藏在 runtime hook 或 scheduler 脚本中。
