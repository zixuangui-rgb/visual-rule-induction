# 服务器交接与运行手册

## 1. 使用方式

本文写给服务器上的 Claude Code。由于本地无法观察服务器的操作系统、Python、CUDA、driver、GPU、scheduler、缓存和网络策略，本文不把安装命令写死。你必须先观测，再选择与服务器匹配的实现。

科学协议不因环境未知而放松。可调整的是“怎样在这台服务器上运行相同实验”，不可调整的是“运行什么实验”。

## 2. 交接包验收

克隆或同步仓库后：

```bash
cd CHECK_REQUIRED_REPOSITORY_ROOT
git status --short
git rev-parse HEAD
find . -maxdepth 3 -type f | sort
```

确认至少存在：

- `config/protocol.json`；
- `config/protocol.lock.json`；
- `config/renderer.json`；
- `docs/PROVENANCE_AND_DECISIONS.zh.md`；
- 三个输出 Schema；
- 四个 Prompt；
- `src/switchdoor_mvp/`；
- `tests/`；
- `scripts/`；
- 本目录全部文档。

记录 Git commit 和 dirty state（若当前同步方式能提供）。它们是 run
审计元数据，不属于 release signature；签名直接绑定实际科学源码逐文件
SHA-256。Dirty checkout 可以用于调试；若 dirty 内容改变科学协议或已签名
源码，不得进入正式 release。

## 3. 先读帮助，不猜命令

当前脚本均支持只读 `--help`：

```bash
./scripts/bootstrap_env.sh --help
./scripts/smoke_test.sh --help
./scripts/verify_release.sh --help
./scripts/server_entry.sh --help

# 阅读帮助后才显式安装与运行 mock smoke
PYTHON_BIN=/absolute/path/to/python ./scripts/bootstrap_env.sh --execute
PYTHON_BIN=/absolute/path/to/python ./scripts/smoke_test.sh
```

并在安装包后检查：

```bash
python -m switchdoor_mvp --help
switchdoor-mvp --help
```

`bootstrap_env.sh` 只有收到精确 `--execute` 时才做 `pip install --no-deps --editable`；Torch/CUDA 和 server extras 仍由服务器按实际环境准备。`smoke_test.sh` 不接收运行参数，只运行无模型 mock smoke。随后运行 Python CLI 及每个子命令的 `--help`。若实际入口不同，以当前 checkout 为准，但必须能映射到协议状态机。

当前 CLI 子命令为：

```text
validate
preflight [--cuda]
prepare-data [--mini]
audit-data --release ...
build-gate-attestation --release ... --model-lock-dir ... \
  --g3-predictions ... --g4-calibration-predictions ... \
  --g4-dev-predictions ... --output ...
freeze-release --release ... --model-lock-dir ... --gates-report ... --output ... \
  --adapter-source /absolute/path/to/reference_adapter.py
model-locks --output ...
evaluate-rgb --manifest ... --public-root ... --prompt ... --output ... \
  --condition ... --processor-lock /absolute/path/processor_interface_lock.json
select-checkpoints --target-lock ... \
  --training-result SEED=/absolute/path/training_result.json --output ...
mock-smoke
run-phase --phase preparation|formal --adapter module:function --auto
resolve-blocker --phase-root ... --expected-signature ... --reason ...
```

先分别运行每个子命令的 `--help`。`--protocol` 与 `--server` 是全局参数，
若需要显式传入，必须放在子命令以前：

```bash
python -m switchdoor_mvp \
  --protocol /absolute/path/protocol.json \
  --server /absolute/path/server.local.json \
  prepare-data
```

不能写成 `python -m switchdoor_mvp prepare-data --server ...`。
`evaluate-rgb` 只生成 label-free raw predictions，不负责私有评分。

### 3.1 默认使用仓库内的参考 adapter

仓库已经提供：

```text
switchdoor_mvp.reference_adapter:build_handlers
```

它是覆盖全部 12 个 stage 的标准实现，不是接口骨架。Preparation 从
`STATIC_CHECKS` 执行到 `FREEZE_RELEASE`；formal 从 `STAGE_A_FROZEN` 执行到
`REPORT`。它负责冻结的数据选择、G0–G5、scorer、checkpoint selector、
六条件 final、private probes、rule-use、bootstrap 和报告；orchestrator
负责顺序、receipt、signature、blocker 和 stage-boundary resume。完整能力
和限制见 `docs/10_REFERENCE_ADAPTER.zh.md`，该文件是服务器必读项。

服务器未知部分通过 `server.local.json` 和外层启动方式处理：

- CUDA/Torch/Transformers/PEFT 的兼容安装；
- 绝对路径、cache、可见 GPU 和磁盘；
- 在已经取得资源的 Slurm allocation 或容器内启动同一个 `run-phase`；
- 不改变请求、样本、分母、训练配方和顺序的进程包装。

参考 adapter 不自行提交 Slurm job。若 `scheduler.kind=slurm`，必须在外层
allocation 中运行；若未检测到分配环境会 fail closed。

只有服务器确实需要兼容性 hook 时，才允许在参考实现外加很薄的自定义
adapter/runtime 包装。它不得复制或替换任何科学逻辑，且入口文件和所有影响
行为的 helper 源文件必须通过重复 `--adapter-source` 纳入 release。Formal
阶段会先验证 release、当前 checkout 全量执行源码和同一 adapter/helper
源码集合的绝对路径与 hash，验证通过以后才允许 import adapter 和调用
factory。缺少 handler、漏锁 helper、路径替换或源码变化都会在执行服务器
代码以前停止。

建议每个 handler 至少产生下面的机器可读证据；文件名可以适应服务器，但
内容语义、分母和 gate 不可改变：

| Stage | 最小机器证据 |
|---|---|
| `STATIC_CHECKS` | 测试命令、退出码、测试数、protocol/provenance/source hashes |
| `SERVER_PREFLIGHT` | 依赖/GPU/BF16/磁盘/网络策略与稳定 environment lock |
| `MODEL_COMPATIBILITY` | 单图/多图/交错图文、最大 9-frame generation smoke 及 completion hash，三份 model lock；strict JSON 由随后 G3/G4 的真实解析验证 |
| `PREPARE_DATA` | prepared path、dataset/artifact manifests 及数量 |
| `G0_G2` | G0/G1/G2 分项统计与 PASS/FAIL |
| `G3_G4` | 七字段计数、Oracle 两个分母与 PASS/FAIL |
| `FREEZE_RELEASE` | release lock 和 signature |
| `STAGE_A_FROZEN` | clean-base audit、全部 raw predictions、私有评分与固定分母 |
| `G5` | 固定 16 条选择证明、逐评测点、in-memory/reload 16/16 |
| `STAGE_B_LORA` | 三 seed 配方、日志、全部 dev 候选、selected adapters/hash |
| `FINAL_EVALUATION` | 三 seed 六条件 raw/parsed/score、probes、rule-use、bootstrap |
| `REPORT` | 机器 summary、完整 Markdown 报告和 deviation/blocker 索引 |

包装脚本的正式形态是：

```bash
./scripts/server_entry.sh \
  /absolute/path/server.local.json \
  switchdoor_mvp.reference_adapter:build_handlers \
  preparation

./scripts/server_entry.sh \
  /absolute/path/server.local.json \
  switchdoor_mvp.reference_adapter:build_handlers \
  formal \
  /absolute/path/release_lock.json
```

中断后只有满足 signature/receipt 合同时才能在末尾加 `--resume`。

`SERVER_PREFLIGHT` 之后不得在同一 preparation 中安装/升级
Transformers、PEFT、Torch、TorchVision，或改变 CUDA、driver、GPU 与稳定
runtime 配置。参考 adapter 会在 `MODEL_COMPATIBILITY`、`G3_G4` 和
`FREEZE_RELEASE` 前重新捕获 environment lock；任何差异都阻断。同一环境若
确需修复，应把唯一、非空的 deviation ID 写入
`server.change_control.approved_environment_deviations`，从而得到新的
server hash/preparation signature，并从 `SERVER_PREFLIGHT` 开始新
preparation；不能 resolve 后沿用旧 environment lock。

模型 cache 也不是“compatibility 时验一次就永久可信”。参考 adapter 在
model lock 建立后、G3/G4 前和 freeze 前都对精确 revision 的
`model_asset_manifest.json` 重哈希；formal CLI 进入模型调用前再复核一次。
每个 preparation/formal phase 还使用非阻塞 OS `flock` 保证单写者；不要让
两个 CLI、两个 Slurm task 或两个 Claude Code 同时操作同一 phase root。
进程退出后 OS 自动释放锁，遗留的 `.phase.lock` 文件本身不代表仍被占用。

如果 active blocker 被代码标记为 recoverable，并且根因已经修复，先审计式
归档它：

```bash
PYTHONPATH=src python -m switchdoor_mvp resolve-blocker \
  --phase-root /absolute/path/to/phase_root \
  --expected-signature EXACT_64_HEX_SIGNATURE \
  --reason "已核实并修复的环境原因"
```

该命令保留原 blocker 及 hash，只解除“active”状态，不自动重跑。之后才可
对同一 phase/signature 显式 `--resume`。只能从最后一个 completed stage
边界恢复；训练 stage 不做 optimizer-step 续训，未完成 attempt 必须从相同
base/seed/data order 的 step 0 写入新 attempt 目录，并保留旧 partial
artifacts。

还有一种无需 `resolve-blocker` 的窄恢复形状：handler 已完成，shared-state
snapshot 已原子提交，但进程恰好在 receipt 提交前崩溃。显式 `--resume` 只在
发现“唯一下一 stage 的一个额外 snapshot”时，才会把该 snapshot 和 active
state 按内容 hash 归档到 `crash_recovery/`、写 recovery record、恢复到最后
一个有 receipt 的 state，再重跑这个 stage。缺 snapshot、多个额外 snapshot、
额外 snapshot 不属于唯一下一 stage，或内容/signature 不符时仍 fail closed。
这和解除 active blocker 是两条不同路径，不能用 crash recovery 绕过 gate
失败。

## 4. 创建 server.local.json

复制：

```bash
cp config/server.example.json config/server.local.json
```

逐项替换所有 `CHECK_REQUIRED_ABSOLUTE_PATH`：

```text
python_executable
repository_root
model_cache_dir
prepared_root
runs_root
```

所有路径必须使用绝对路径。这里的 `repository_root` 是这个独立 Git
checkout 自身的根目录，也就是直接包含 `config/`、`docs/`、`src/` 的目录；
不得再指向外层 `jepa-cdx`。原始会议纪要和早期计划不需要复制到服务器。
`server.local.json` 不提交 Git。

### 4.1 Network

```json
{
  "allow_download_during_preparation": false,
  "offline_during_formal_run": true
}
```

若模型未缓存，允许在 preparation 阶段把第一个值显式改为 `true`，下载并验证 revision/hash 后恢复离线。Formal run 不应隐式联网。

### 4.2 Runtime

需要核实：

- `visible_gpu_ids`；
- `evaluation_gpu_id`；
- `max_parallel_lora_jobs`，只允许 1、2、3；这是环境调度上限，不改变三个
  seed 彼此独立的协议；
- `dataloader_workers`；
- `micro_batch_size × gradient_accumulation_steps = 16`；
- `world_size_per_lora_job=1`；
- `attention_implementation`；
- `device_map_strategy`；
- `gradient_checkpointing`；
- BF16；
- 实际 GPU 名。

示例中的四张 H800 是预期而非已知事实。若实际设备不同，记录偏差。只有在 BF16、多图片 forward 和冻结配方均能满足时，才可以继续同一协议。

服务器配置采用封闭白名单：attention 只能是 `auto/eager/sdpa/flash_attention_2`，device-map 只能是 `single_gpu/explicit`，scheduler 只能是 `none/slurm`，不能增加科学覆盖字段。内置 `model-locks/evaluate-rgb` 路径当前只接受 `single_gpu`；`explicit` 预留给经过测试的服务器 adapter。协议允许在 effective batch=16、world size=1 下表达不同 micro/accumulation 拆分，但当前 v1 审计 collator 只支持 `micro_batch_size=1`、因此开箱执行应使用 1×16。其他拆分只有在实现等价 multimodal collator、增加测试并登记环境适配后才可使用。

当前 `DefaultRuntime` 会在 `evaluation_gpu_id` 上顺序执行三个 seed；它不会仅因
`max_parallel_lora_jobs>1` 就自动并行。若服务器要并行，必须实现并测试一个
仅改变 job/GPU 分配的环境 hook，保证每个 seed 仍为 `world_size=1`、从同一
干净 base 独立开始、写入独立目录，并把 wrapper/helper 源码全部纳入 release。

### 4.3 Scheduler

`kind: none` 表示直接进程。服务器使用 Slurm、容器或其他 scheduler 时，可以增加一个外层启动脚本或使用实现支持的 scheduler 字段，但不能把三个 LoRA seed 改成一次共享参数的 DDP 训练。三 seed 是三个独立训练重复。

## 5. Python/CUDA 环境

### 5.1 先观测

记录：

```bash
uname -a
python --version
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

不要直接安装默认 PyPI Torch。应根据服务器 driver、CUDA module、已有容器或集群推荐方式选择兼容构建。

### 5.2 建议隔离

使用服务器允许的 venv、conda 或容器。环境中需要本项目本身和 `pyproject.toml` 的 server 依赖。Torch 单独按服务器环境安装。

安装后至少记录：

```text
python version
pip/conda lock
torch version and build
CUDA runtime and driver
transformers
peft
accelerate
safetensors
当前 checkout 实际解析出的其他依赖
GPU name and memory
```

依赖版本若与本地建议不同但通过完整兼容性 smoke，可作为环境适配；若导致模型结构、Processor 或生成语义变化，停止并评估。

## 6. 模型准备

唯一 checkpoint：

```text
Qwen/Qwen3.5-2B
15852e8c16360a2fea060d615a32b45270f8a8fc
```

准备阶段：

1. 检查 cache 是否已有完整 snapshot；
2. 必要时只下载上述 revision；
3. 验证 snapshot revision 和文件 hash；
4. 从同一 revision 加载 Processor，导出并哈希 chat template 与 preprocessor config；
5. 验证 `apply_chat_template`、`add_generation_prompt=true`、chronological image order、padding=longest、packing=false；
6. 验证 renderer frame 在 Processor 前没有被 resize，输入或目标截断会 fail closed；
7. 之后将 formal run 切为 offline。

使用当前 CLI 的 `model-locks --output /absolute/path/model_locks` 后，应得到：

```text
model_asset_manifest.json
processor_interface_lock.json
lora_target_lock.json
```

第一份文件必须枚举服务器 cache 中实际 snapshot 的全部资产 hash，并在
freeze 和 formal 启动时现场重验；后两份分别锁定输入接口和 LoRA 精确目标。

不能因下载/加载失败换模型或使用浮动 `main`。

## 7. 静态测试

优先使用仓库脚本；若脚本尚未适配服务器，可依据 `--help` 调用
`python -m unittest discover -s tests` 和 CLI。要求：

- protocol 与 Schema 检查；
- environment/executor；
- renderer deterministic hash；
- generator counts 与唯一可辨识；
- split/leakage；
- public/private 权限边界；
- parser；
- controls 与 probes；
- model/LoRA freeze contract；
- group statistics；
- artifact resume；
- document contract；
- mini pipeline。

静态测试只使用 fake backend 或极小 fixture，不接触正式 final。

### 7.1 本地交接前验收记录

2026-07-25 在开发机当前代码快照上完成了以下无模型验收：

- 130/130 项 `unittest` 通过；
- 正式规模 prepared tree 独立生成两次，每次均为 116 group、464 episode、
  32 perception fixture；
- 两次 semantic SHA-256 均为
  `a6902c4b47a4b988bc8776a846c8f4e1658a28ce0793392bd1042abf67ee1b8e`；
- 两次 artifact manifest SHA-256 均为
  `c621bcff2931447183a1c78998ade62de5e2b9098c80c8602830ebd6748555da`；
- prepared-tree 全量审计和复现一致性检查通过。

这是“代码和确定性数据管线可以交接”的验收，不是正式实验结果。开发机没有
下载/运行 Qwen3.5-2B，没有 CUDA/BF16 现场证据，没有 G3/G4 真实 prediction，
也没有 Stage A、G5 或 LoRA。服务器不能复用这些临时目录代替现场生成；必须
用收到的源码重新执行并保存自己的 manifest、receipt 和 release signature。

## 8. Server preflight

正式记录以下 smoke：

1. 单图 perception request；
2. 多图时序 request，并证明顺序为 chronological、Processor 前未 resize；
3. 图片—动作交错 request；
4. non-thinking 严格 JSON；
5. BF16 forward；
6. chat template、generation prompt、padding/packing 与 truncation fail-closed；
7. 峰值显存和延迟；
8. 在独立子解释器中做一次性 adapter injection，不执行 optimizer；
9. 等待子进程完全退出，并保存 child PID/return code/参数审计。
10. 用协议最大输入做 BF16 smoke：8 个 action、9 张按时间排列的 frame，
    且 `image_grid_thw` 恰有 9 行，不能只检查非空 `pixel_values`。

`SERVER_PREFLIGHT` 必须落盘 `environment_lock.json`。它冻结依赖、Torch/CUDA/
driver、BF16、GPU 能力画像、runtime 白名单配置和 formal-offline 策略，但不
冻结节点 UUID 或 GPU 逻辑编号，因此允许能力等价的节点。Freeze 会把它作为
科学 source record 绑定；formal 中每次真实模型加载、推理或训练前都会重新
采集并比较。包、driver、GPU profile、attention/device/batch 等 runtime
语义变化时停止，不能沿用旧 release 静默继续。

`DefaultRuntime.preflight` 本身只检查环境并生成 lock，不能把它的 PASS 解释为
已经跑过吞吐 benchmark。模型兼容性通过后、Stage A 前，可以在不接触 final
且不创建 optimizer 的最长 9-frame fixture 上额外测 20 次 frozen inference，
保存为 `T20`。不得在这里预跑 50 个 LoRA optimizer step，因为这会违反
“Stage A 早于任何 optimizer step”。

训练 `T50` 只能在 Stage A receipt 完成以后，从正式 G5 同一配方的前 50 个
optimizer step 计时获得；不得额外另跑一组训练，也不得为 benchmark 改 G5
数据、顺序、步数或配方。两项计时都是 operator/运行 artifact 中需要补齐的
`CHECK_REQUIRED`，当前 reference adapter 不会因 preflight PASS 自动声称它们
已经完成。

## 9. 数据准备和 gates

根据 CLI 当前帮助执行 prepare。完成后核对：

```text
32 perception fixtures
4 calibration groups / 16 episodes
64 train groups / 256 episodes
16 dev groups / 64 episodes
32 final groups / 128 episodes
```

正式 history 为 5 或 7 个动作，始终不超过 8；每条 frames=actions+1。组内四规则 final public state 和 final PNG hash必须完全相同。

依次运行：

- G0：executor/replay/balance；
- G1：100% unique compatible rule；
- G2：metadata/split/shortcut/control audit；
- G3：每项至少 29/32；
- G4：calibration 至少 15/16，dev 至少 58/64。

G3/G4 的预测还必须附带 backend identity 证据。正式 evidence 只接受精确
`Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc` 的 Hugging
Face clean base：无 adapter、无可训练参数、无 LoRA tensor。注入 fake/test
runtime 只可用于本地合同测试；其 release 会带 `test_only` marker，formal
CLI 必须拒绝。

G3 失败时可以只根据 calibration 证据调整 renderer，但调整后必须新建
prepared dataset、重渲染全部正式 split 并重跑受影响 gates。G4 失败时可以
修 Prompt/序列化/parser，但必须在查看 final 结果以前完成；由于 prepared
release 内也保存 Prompt/Schema 锁副本，修复后同样应重建 prepared dataset，
形成新 release 并重跑 G0–G4。不得原地覆盖旧 prepared 目录。

## 10. Freeze release

Freeze 以前必须已经确定：

- 实际模型/Processor hash；
- `model_asset_manifest.json` 已在当前 cache 上重验；
- LoRA 精确 target module 名称；
- Prompt、Schema、renderer；
- 数据 manifests；
- controls donor maps；
- probes 与 subset；
- 三 seed、配方和 checkpoint 选择；
- scorer 和 bootstrap；
- generator、executor、scorer、statistics 等科学源码逐文件 hash；
- run order。

`verify_release` 必须产生 release signature。签名形成后，prepared release 只读；修改任何绑定文件都会使后续 resume 失败。

不得手工撰写或修改 G0–G4 的 PASS、计数和分母。标准 reference adapter 会在
`G3_G4` stage 内调用 `write_gate_attestation`；它从 prepared tree、32 条
perception prediction、16 条 calibration Oracle prediction 和 64 条 dev
Oracle prediction 重新计算 G0–G4，再生成 attestation。

若为了诊断而分步运行，必须使用同一 writer CLI：

```bash
PYTHONPATH=src python -m switchdoor_mvp \
  --protocol /absolute/path/config/protocol.json \
  --server /absolute/path/config/server.local.json \
  build-gate-attestation \
  --release /absolute/path/prepared/switchdoor-v1-SEMANTIC_HASH_PREFIX \
  --model-lock-dir /absolute/path/model_locks \
  --g3-predictions /absolute/path/g3_perception.predictions.jsonl \
  --g4-calibration-predictions /absolute/path/g4_calibration.predictions.jsonl \
  --g4-dev-predictions /absolute/path/g4_dev.predictions.jsonl \
  --output /absolute/path/g0_g4_attestation.json
```

`freeze-release` 不信任 attestation 的自报结果。它会再次调用
`gate_validation.py`，从底层 evidence 独立重放 G0/G1、审计 G2，并用冻结
scorer 重算 G3/G4；同时核对 protocol、prepared dataset、artifact manifest、
三份 model lock、绝对普通文件路径和 SHA-256。伪 PASS、修改 prediction、
错误分母、漏行、重复 ID、请求/回复 hash 不一致、symlink 或 evidence
替换都会被拒绝。成功 evidence 本身也进入 release source records。

当前包装脚本的参数顺序可先用 `--help` 复核，模板为：

```bash
PYTHON_BIN=/absolute/path/to/python ./scripts/verify_release.sh \
  /absolute/path/server.local.json \
  /absolute/path/prepared/switchdoor-v1-SEMANTIC_HASH_PREFIX \
  /absolute/path/model_locks \
  /absolute/path/G0_G4_attestation.json \
  /absolute/path/release_lock.json \
  --adapter-source /absolute/path/to/src/switchdoor_mvp/reference_adapter.py
```

`--adapter-source` 至少出现一次。使用标准 adapter 时应锁定当前 checkout 的
`reference_adapter.py`；若有经过审批的环境 wrapper，其入口和所有会影响
行为的 helper 源文件都要逐个重复传入。Formal `run-phase` 会重新核对同一
源码集合与 release 中的绝对路径/hash，并在 import adapter 以前先复核 release
内全部 source record、prepared/model locks 和当前 checkout 执行源码；不匹配
则拒绝执行。

Freeze 还会写入并签名 `preparation_phase_binding.json`，其中固定真实
preparation phase root、preparation signature、完整 stage 顺序，以及
FREEZE 以前每个 completed receipt 的绝对路径与 hash。Formal `REPORT` 必须
从这份 binding 找到原 preparation run，重验全部 receipt，并证明
`FREEZE_RELEASE` receipt 精确绑定当前传入的 `release_lock.json`；不得根据
目录结构猜一个 preparation root，也不得拼接另一次准备运行的证据。

## 11. Stage A

从全新进程和磁盘重载 base：

1. 审计 trainable 参数为 0；
2. 审计 adapter module 为 0；
3. 对 final 和预注册 controls 每个 request 生成一次；
4. 保存完整 raw output；
5. 严格 parse；
6. 写 Stage A receipt；
7. 完成评分后封存。

在 Stage A receipt 完成以前，不得运行 G5 或任何训练命令。

## 12. G5 与 Stage B

G5 只使用固定 4 个完整 train scenario group，共 16 条。最多 200 optimizer steps，10 step 一评测。通过后：

- 标准 reference adapter 在一张 `evaluation_gpu_id` 上顺序运行三个 seed；
- 经过测试并冻结源码的纯环境 hook 可以把三个 `world_size=1` seed 分配到
  不同 GPU，但不能共享参数、optimizer 或数据进度；
- 每 seed 最大 200 steps；
- 20 step 一次 dev；
- checkpoint 只由 dev 和冻结 tie-breaker 选择。

训练以 scenario group block 为 shuffle 单位，组内固定 C0、C1、C2、C3。Optimizer 固定 `adamw_torch`，betas `(0.9,0.999)`、epsilon `1e-8`，scheduler 固定 linear。禁止使用多 seed 共享 optimizer、把 seed 当成 DDP rank，或让一个 seed 使用多卡 world size。每个 seed 是独立模型副本。

三个 seed 全部完成后，用冻结 selector 一次性形成选择 manifest：

```bash
PYTHONPATH=src python -m switchdoor_mvp select-checkpoints \
  --target-lock /absolute/path/model_locks/lora_target_lock.json \
  --training-result 2026072411=/absolute/path/seed_2026072411/training_result.json \
  --training-result 2026072412=/absolute/path/seed_2026072412/training_result.json \
  --training-result 2026072413=/absolute/path/seed_2026072413/training_result.json \
  --output /absolute/path/selected_checkpoints_manifest.json
```

每个 `training_result.json` 必须绑定正式 seed、完整 200 optimizer steps、
合法 dev best step 和同目录下的选定 adapter tree。Manifest 不可覆盖。
参考 adapter 不信任 runtime 自报完成：G5 和三个正式 seed 都会现场重建并
核对完整 eval-step 表、scenario-group 数据顺序/digest、optimizer 合同、
每个 checkpoint 的 `training_state.json`、全部 validation snapshot、adapter
tree、dev selector 结果，以及内存对象与序列化 `training_result.json`。
任何缺项、路径替换或数值差异都会在 checkpoint 进入 final 前停止。
LoRA `evaluate-rgb` 除通用参数外，必须同时给出：

```text
--seed <对应正式seed>
--adapter <该seed的选定adapter目录>
--selected-checkpoints-manifest <上述manifest>
--target-lock <同一lora_target_lock.json>
```

CLI 会现场重算 training result、adapter tree 与 target lock，并拒绝未被
manifest 选中的 checkpoint。Frozen `evaluate-rgb` 不传这四个 adapter 参数。

## 13. Final 与报告

每个选定 LoRA adapter 在 frozen 使用过的同一 final 和条件上一次性生成。完成：

- strict parse；
- Exact Match、字段、confusion；
- private probes；
- rule-use subset；
- group-level paired bootstrap；
- 阈值判定；
- 资源和偏差汇总。

用 `08_RESULTS_TEMPLATE.zh.md` 生成最终报告。无论结论正负，都保留 raw responses 和失败。

## 14. 1–2 天目标的正确理解

1–2 天是指环境、代码和模型工具链准备好后的正式运行窗口，不包含未知服务器
从零安装、网络下载或修复目标机上的 Transformers/CUDA 兼容问题。仓库已提供
12 阶段 reference adapter，但它仍不能替代服务器现场依赖和硬件验证。

### 14.1 必须按目标机器现场估时

不要在未看到服务器时承诺固定小时数。当前实现 `batch_size=1`。模型兼容性
通过后、Stage A 前，可用不接触 final 的最长输入（8 actions、9 frames）做
20 次无 retry frozen-inference benchmark，记总墙钟为 `T20`。`T50` 不能
在 Stage A 前另做训练 benchmark；它必须取自 Stage A 完成后正式 G5 前 50 个
optimizer step 的真实墙钟。这样估时本身不会打破因果顺序。正式调用量按当前
代码上界核对如下：

```text
G3/G4                       = 32 + 16 + 64             = 112 generations
Stage A 六条件              = 6 × 128                  = 768 generations
三 LoRA checkpoint 六条件   = 3 × 6 × 128              = 2304 generations
rule-use                    = 4 checkpoints × 4 × 16  = 256 generations
Stage B dev                 = 3 × (200/20) × 64       = 1920 generations
G5 eval + reload            = (200/10) × 16 + 16      = 336 generations
合计上界                    = 5696 generations
```

其中 rule-use 的四个 checkpoint 是 frozen 加三个 LoRA seed，四个条件是
Oracle/Predicted/Wrong/No-rule。除此之外，Stage B 每次 dev 还会对 64 条做
completion-loss forward，G5 每次评测对 16 条做同类 forward，共约
`3×10×64 + 20×16 = 2240` 次 loss-only example forward；它们不能漏出估时。

这里的 `5696` 是正式核心矩阵 generation 数，而不是整个 preparation 的
调用总上界：它包含上表 G3/G4，但不包含 MODEL_COMPATIBILITY 的一次
generation，也不包含另行预声明的 T20 benchmark。最终墙钟只能由目标
H800 上的 T20/T50 和实际 I/O/排队时间估算。

训练上界是 G5 200 step 加三个 seed 各 200 step，共 800 optimizer steps，
因此只作一阶外推时：

```text
T_generation_upper ≈ (5696 / 20) × T20
T_training_kernel_upper ≈ (800 / 50) × T50 = 16 × T50
T_total ≈ 环境/下载/排队 + T_generation_upper + T_training_kernel_upper
          + dev/G5 loss forward + checkpoint 保存/重载 + scorer/report I/O
```

`T20` 应覆盖最长 9 帧输入；纯文本 Oracle 可能更快，但不能用它低估 RGB。
`T50` 因来自正式 G5，必须天然使用 effective batch 16、BF16、同 attention
backend 和实际 gradient-checkpointing 设置；若尚未到 G5，只能报告训练
时长 `UNKNOWN`，不能伪造事前数字。默认 reference adapter 顺序运行三个 seed；
若使用已测试并冻结源码的多 GPU 环境 hook，应按实际并行关键路径重算墙钟，
不能简单把 GPU 数除进科学调用数。最终报告保存 benchmark 原始记录、峰值
显存和外推误差；任何公式都不是 1–2 天完成保证。

资源不足时的优先级：

1. formal v1 不牺牲 G0–G5、三个 seed、六条件、private probes、16 条
   rule-use 或任一固定分母；
2. 可以把三个 seed 串行并延长墙钟；
3. 时间不够时，停止并把 formal v1 报为 `PARTIAL/INVALID`，不能在同一
   release 内删 stage 或补写较弱结论；
4. 若确实要先做单 seed 或延期 rule-use，只能在 formal 开始前另开并预先声明
   一个不同 run root/signature 的 exploratory/engineering phase；
5. exploratory 结果不得套用正式三 seed 稳定性判据，不减 final、不删负对照、
   不挑最好 seed、不换模型，也不能冒充 formal v1。

## 15. 交接给人的最小状态报告

每次停止时报告：

```text
phase / preparation_signature 或 release_signature
phase_root
last completed stage
current stage and PID/job ID
Git commit and dirty hash（若可得，仅审计元数据）
signed scientific source hashes
model revision/hash
prepared path
runs path
passed/failed gates
next exact command
environment deviations
scientific deviations
blockers
```

不要只说“正在训练”或“跑完了”。状态必须能让另一个操作者在不猜测的情况下继续。
