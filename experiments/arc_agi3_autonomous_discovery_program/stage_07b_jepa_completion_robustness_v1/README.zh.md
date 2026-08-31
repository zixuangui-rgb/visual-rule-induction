# Stage 7B：JEPA Completion Robustness

本包是 Stage 7 的一次性正式后继实验。它冻结 V-JEPA、P0、typed oracle rule 和
real-history guard，只检验两个因素：`single/mean4 scalar-cost readout` 与
`H1/depth<=2 receding-horizon planning`。九个新 V-cost heads 仍使用 Stage 7 的同一训练合同，
不训练 V-JEPA、P0、P-cont 或 LLM。

唯一科学事实源是 `config/experiment.json`；设计解释见 `EXPERIMENT_PROTOCOL.zh.md`；服务器执行边界
见 `CLAUDE.md`；两个适配器接口见 `SERVER_RUNTIME_ADAPTER.zh.md`；允许回传的字段见
`RESULT_CAPSULE.zh.md`。源码、测试和打包通过只表示参考实现可执行，不能写成模型实验结果。

## 本地模型无关检查

```bash
uv sync --extra test
uv run switchdoor-stage7b audit-config
uv run switchdoor-stage7b smoke
uv run pytest
uv run ruff check .
```

这些命令不训练、不调用模型、不生成正式 roots，也不产生 formal score。

## 服务器正式执行顺序

下面的路径只是占位符。服务器可调整 Python/CUDA、设备、并行、缓存和路径，但不得改变科学配置、
模型状态、随机顺序、固定分母或评分。所有正式输出均为 create-once；先在非正式合成 fixture 上验证
适配器，再创建正式 ledger。

### 1. 重新验证 Stage 7 并建立上游绑定

先从 Stage 7 的完整 confirmation receipts 派生 checkpoint registry：

```bash
switchdoor-stage7b stage7-checkpoint-registry \
  --stage7-scientific-freeze /SERVER/STAGE7/scientific_freeze.json \
  --stage7-selection-lock /SERVER/STAGE7/selection_lock.json \
  --confirmation-training-receipts /SERVER/STAGE7/confirmation_training_receipts.json \
  --output /SERVER/STAGE7B/state/stage7_checkpoint_registry.json
```

随后用实际 Stage 7 config、freeze、score、capsule、execution source receipt、confirmation manifest、
historical union、selection lock 和刚生成的 registry 构造 `upstream_binding.json`。必须使用
`upstream-binding` 子命令，不能手填 result state 或 digest。最终 `model-lock` 和唯一正式入口
`formal-evaluate` 会再次读取这些实体并重放同一绑定。

```bash
switchdoor-stage7b upstream-binding \
  --stage7-scientific-config /SERVER/STAGE7/config/experiment.json \
  --stage7-scientific-freeze /SERVER/STAGE7/scientific_freeze.json \
  --stage7-formal-score /SERVER/STAGE7/formal_score.json \
  --stage7-result-capsule /SERVER/STAGE7/result_capsule.json \
  --stage7-execution-source-receipt /SERVER/STAGE7/confirmation_execution_source_receipt.json \
  --stage7-confirmation-manifest /SERVER/STAGE7/confirmation_root_manifest.json \
  --stage7-checkpoint-registry /SERVER/STAGE7B/state/stage7_checkpoint_registry.json \
  --stage7-historical-union /SERVER/STAGE7/historical_exclusion_union.json \
  --stage7-selection-lock /SERVER/STAGE7/selection_lock.json \
  --output /SERVER/STAGE7B/state/upstream_binding.json
```

### 2. 完成九个登记训练任务并锁定模型

```bash
switchdoor-stage7b training-roster \
  --output /SERVER/STAGE7B/state/training_roster.json
```

对 roster 中九个任务复用 Stage 7 V-cost 训练实现。每个任务必须继承同一 base 的架构、数据、
materialization、P-cont producer、loss、optimizer、effective batch、update budget 和 final-update rule；
唯一允许改变的是登记的 order seed。不得按性能删 head、换 seed 或重跑。

将九份完整 Stage 7-format first-final receipts 收集后，先标准化：

```bash
switchdoor-stage7b new-training-receipts \
  --stage7-training-receipts /SERVER/STAGE7B/private/stage7_training_receipts.json \
  --upstream /SERVER/STAGE7B/state/upstream_binding.json \
  --stage7-checkpoint-registry /SERVER/STAGE7B/state/stage7_checkpoint_registry.json \
  --stage7-scientific-freeze /SERVER/STAGE7/scientific_freeze.json \
  --stage7-selection-lock /SERVER/STAGE7/selection_lock.json \
  --output /SERVER/STAGE7B/state/new_training_receipts.json
```

在 `model-lock` 之前先由当前安装的 core 源码与各阶段科学配置生成路径无关的
`core_source_manifest.json`。`source_revision` 由该 manifest 的文件字节自动派生，禁止手填 Git
commit、标签或任意字符串：

```bash
switchdoor-stage7b core-source-manifest \
  --output /SERVER/STAGE7B/state/core_source_manifest.json
```

随后运行 `model-lock`，传入同一份 manifest，并在 fresh roots 物化前再次重放全部真实上游：

```bash
switchdoor-stage7b model-lock \
  --upstream /SERVER/STAGE7B/state/upstream_binding.json \
  --training-receipts /SERVER/STAGE7B/state/new_training_receipts.json \
  --stage7-scientific-config /SERVER/STAGE7/config/experiment.json \
  --stage7-checkpoint-registry /SERVER/STAGE7B/state/stage7_checkpoint_registry.json \
  --stage7-scientific-freeze /SERVER/STAGE7/scientific_freeze.json \
  --stage7-formal-score /SERVER/STAGE7/formal_score.json \
  --stage7-result-capsule /SERVER/STAGE7/result_capsule.json \
  --stage7-execution-source-receipt /SERVER/STAGE7/confirmation_execution_source_receipt.json \
  --stage7-confirmation-manifest /SERVER/STAGE7/confirmation_root_manifest.json \
  --stage7-historical-union /SERVER/STAGE7/historical_exclusion_union.json \
  --stage7-selection-lock /SERVER/STAGE7/selection_lock.json \
  --core-source-manifest /SERVER/STAGE7B/state/core_source_manifest.json \
  --output /SERVER/STAGE7B/state/model_roster_lock.json
```

Manifest 绑定 Stage 7B core、被调用的 Stage 7/6/5/4B/4、基础 SwitchDoor 与 three-level
environment 的 Python/config 字节；不绑定 README、缓存、服务器绝对路径、GPU 型号或框架 patch
版本。模型锁完成前不得生成正式 roots；manifest 发布后若上述受保护字节变化，必须重新开始
manifest/model-lock/root 链，不能沿用旧 roots。

### 3. 构造排除集、fresh roots 与 8448 行 roster

```bash
switchdoor-stage7b build-exclusions \
  --stage7-historical-union /SERVER/STAGE7/historical_exclusion_union.json \
  --stage7-confirmation-manifest /SERVER/STAGE7/confirmation_root_manifest.json \
  --stage7-selection-lock /SERVER/STAGE7/selection_lock.json \
  --output /SERVER/STAGE7B/private/exclusion_union.json

switchdoor-stage7b audit-exclusions \
  --exclusions /SERVER/STAGE7B/private/exclusion_union.json \
  --stage7-historical-union /SERVER/STAGE7/historical_exclusion_union.json \
  --stage7-confirmation-manifest /SERVER/STAGE7/confirmation_root_manifest.json \
  --stage7-selection-lock /SERVER/STAGE7/selection_lock.json

switchdoor-stage7b generate-roots \
  --exclusions /SERVER/STAGE7B/private/exclusion_union.json \
  --model-lock /SERVER/STAGE7B/state/model_roster_lock.json \
  --output /SERVER/STAGE7B/private/fresh_roots.json

switchdoor-stage7b audit-roots \
  --roots /SERVER/STAGE7B/private/fresh_roots.json \
  --exclusions /SERVER/STAGE7B/private/exclusion_union.json \
  --model-lock /SERVER/STAGE7B/state/model_roster_lock.json

switchdoor-stage7b design \
  --roots /SERVER/STAGE7B/private/fresh_roots.json \
  --exclusions /SERVER/STAGE7B/private/exclusion_union.json \
  --model-lock /SERVER/STAGE7B/state/model_roster_lock.json \
  --output /SERVER/STAGE7B/private/confirmation_roster.json

switchdoor-stage7b validate-roster \
  --roster /SERVER/STAGE7B/private/confirmation_roster.json \
  --roots /SERVER/STAGE7B/private/fresh_roots.json \
  --model-lock /SERVER/STAGE7B/state/model_roster_lock.json
```

### 4. 在第一次正式模型调用前创建 first-final ledger

```bash
switchdoor-stage7b first-final-claims \
  --roster /SERVER/STAGE7B/private/confirmation_roster.json \
  --output /SERVER/STAGE7B/state/first_final_claims.json

switchdoor-stage7b init-claim-ledger \
  --roster /SERVER/STAGE7B/private/confirmation_roster.json \
  --first-final-claims /SERVER/STAGE7B/state/first_final_claims.json \
  --ledger /SERVER/STAGE7B/private/first_final.sqlite3
```

初始化会先原子写入全部 8448 个 `CLAIMED`。之后每一行只能通过：

```bash
switchdoor-stage7b run-claimed-trace \
  --ledger /SERVER/STAGE7B/private/first_final.sqlite3 \
  --runner-adapter server_stage7b_runtime:make_runner \
  --runner-config /SERVER/STAGE7B/runtime.json
```

该命令在调用 runner 前持久化唯一 `ACQUIRED`，随后把第一份 raw trace 与 finalization receipt 原子
封存为 `FINALIZED`。不同 block 可以并行；同一 block 的 acquisition 必须遵循冻结的
`order_within_block=0..10`。不得绕开 ledger 预计算正式结果。

当前实现没有 step-level durable trace journal，也没有 recovery/second-compute API。若 acquisition 后
进程、机器或 runner 异常，本次 ledger 会留下不可完成 lease；不得重算该行，应将本轮登记为
`SERVER_EXECUTION_INTERRUPTED` 的 invalid execution。正因如此，正式 ledger 前必须完成非正式预检。

全部 8448 行完成后导出：

```bash
switchdoor-stage7b export-claim-ledger \
  --ledger /SERVER/STAGE7B/private/first_final.sqlite3 \
  --roster /SERVER/STAGE7B/private/confirmation_roster.json \
  --first-final-claims /SERVER/STAGE7B/state/first_final_claims.json \
  --raw-traces-output /SERVER/STAGE7B/private/raw_traces.jsonl \
  --finalization-receipts-output /SERVER/STAGE7B/private/finalization_receipts.jsonl \
  --snapshot-output /SERVER/STAGE7B/state/claim_ledger_snapshot.json
```

snapshot 必须重放 8448 条 `CLAIMED`、8448 条 `ACQUIRED`、8448 条 `FINALIZED`。

### 5. 唯一正式入口：原子重放、评分、诊断与 capsule

正常正式结果只有一个入口：`formal-evaluate`。它一次性读取 raw traces、claims、finalization
receipts、ledger snapshot、roster、roots、exclusion、model lock、core source manifest、九份训练
receipts、全部 Stage 7 实体、模型 runtime adapter、运行配置和闭集 incident 计数，不得省略：

```bash
switchdoor-stage7b formal-evaluate \
  --raw-traces /SERVER/STAGE7B/private/raw_traces.jsonl \
  --first-final-claims /SERVER/STAGE7B/state/first_final_claims.json \
  --finalization-receipts /SERVER/STAGE7B/private/finalization_receipts.jsonl \
  --claim-ledger-snapshot /SERVER/STAGE7B/state/claim_ledger_snapshot.json \
  --roster /SERVER/STAGE7B/private/confirmation_roster.json \
  --roots /SERVER/STAGE7B/private/fresh_roots.json \
  --exclusions /SERVER/STAGE7B/private/exclusion_union.json \
  --model-lock /SERVER/STAGE7B/state/model_roster_lock.json \
  --upstream /SERVER/STAGE7B/state/upstream_binding.json \
  --training-receipts /SERVER/STAGE7B/state/new_training_receipts.json \
  --stage7-scientific-config /SERVER/STAGE7/config/experiment.json \
  --stage7-checkpoint-registry /SERVER/STAGE7B/state/stage7_checkpoint_registry.json \
  --stage7-scientific-freeze /SERVER/STAGE7/scientific_freeze.json \
  --stage7-formal-score /SERVER/STAGE7/formal_score.json \
  --stage7-result-capsule /SERVER/STAGE7/result_capsule.json \
  --stage7-execution-source-receipt /SERVER/STAGE7/confirmation_execution_source_receipt.json \
  --stage7-historical-union /SERVER/STAGE7/historical_exclusion_union.json \
  --stage7-confirmation-manifest /SERVER/STAGE7/confirmation_root_manifest.json \
  --stage7-selection-lock /SERVER/STAGE7/selection_lock.json \
  --core-source-manifest /SERVER/STAGE7B/state/core_source_manifest.json \
  --runtime-adapter server_stage7b_runtime:make_model_runtime \
  --runtime-config /SERVER/STAGE7B/runtime.json \
  --incidents /SERVER/STAGE7B/state/incidents.json \
  --output-dir /SERVER/STAGE7B/formal/final
```

`incidents.json` 必须且只能包含四个非负整数：`scientific_deviation_count`、
`resolved_infrastructure_incident_count`、`unresolved_validity_threat_count` 和
`unresolved_nonvalidity_incident_count`。前者或 validity threat 非零会 fail closed。

`formal-evaluate` 先重放当前 source manifest；再在一次性子进程中运行模型 adapter。子进程只把
V-JEPA/P0/V-cost 的 tensor state、checkpoint/source 路径和目标 `formal_core_device` 物化为临时数据
bundle，不把 adapter 的 module、class、forward、hook 或全局状态带入 formal core。Formal core
重新验证 checkpoint/source/state/schema，用登记 factory 重建 canonical modules，并在同一进程、同一
内存链中依次完成：

```text
exact execution audit -> formal score -> scorer-private diagnostic
-> formal run receipt -> bounded result capsule
```

开始前 `/SERVER/STAGE7B/formal` 父目录必须已经存在，而 `/SERVER/STAGE7B/formal/final` 必须不存在。
所有步骤先写同父目录临时目录；完整成功并再次验证
source、model lock 与临时 materialization 后，才一次原子发布目标目录。主重放、评分、合同或发布失败
时不留下部分正常包。诊断基础设施失败是唯一允许降级的分支：包内写入
`INCOMPLETE/DIAGNOSTIC_INFRASTRUCTURE_FAILURE` summary，不写 diagnostic rows/runner receipt，但不改写
已经有效的主实验结果。

成功目录固定包含：

- `replayed_episodes.jsonl`、`execution_audit.json`、`formal_score.json`；
- `diagnostic_summary.json`；core diagnostic producer 完成时另有 `diagnostic_rows.jsonl` 和
  `diagnostic_runner_receipt.json`，即使其中的模型输出失败使 summary 为 `INCOMPLETE`；只有诊断基础设施
  失败时省略这两个文件；
- `core_source_manifest.json`、`formal_run_receipt.json`、`result_capsule.json`。

Runtime 临时 tensor bundle 在发布前删除。上述独立文件除 `result_capsule.json` 外都留在服务器；
capsule 内允许包含登记的 bounded `formal_run_receipt` 字段及其 digest，但不得额外回传独立 receipt
文件。

可额外运行下面的命令做结构、digest 和内部交叉绑定检查，但它们不会把任意文件“升级”为正式结果；
正式性只来自同一次 `formal-evaluate` 原子包：

```bash
switchdoor-stage7b validate-score \
  --score /SERVER/STAGE7B/formal/final/formal_score.json

switchdoor-stage7b validate-diagnostic \
  --diagnostic-summary /SERVER/STAGE7B/formal/final/diagnostic_summary.json

switchdoor-stage7b validate-capsule \
  --capsule /SERVER/STAGE7B/formal/final/result_capsule.json
```

Qualification 同时要求固定分母完整、primary/cost-saving/true-vs-wrong rule-completion 三个 contrast
各自 `estimate > 0` 且 `CI lower > 0`，以及六个 base x mapping cell 各至少两个不同成功 roots。
低分、点估计不为正、CI 跨零或某个 head 较弱都是有效阴性/未确认结果，不得转成 invalid。

### 6. Invalid 路径与唯一允许回传的 capsule

若任一科学有效性条件失败，`formal-evaluate` 不发布正常目录。服务器应根据已经确认的事实构造闭集
invalid report，再用 `invalid-capsule` 生成 `formal_model_result=false` capsule；不得手工拼装正常
score、receipt 或 capsule。

`invalid_report.json` 必须且只能有以下三个字段；`available_provenance` 只放故障前已经确认的已登记
digest/source revision，不确定时留空，不能猜测：

```json
{
  "available_provenance": {},
  "reason_codes": ["SERVER_EXECUTION_INTERRUPTED"],
  "incidents_and_deviations": {
    "scientific_deviation_count": 0,
    "resolved_infrastructure_incident_count": 0,
    "unresolved_validity_threat_count": 0,
    "unresolved_nonvalidity_incident_count": 1
  }
}
```

允许的 invalid reason codes 只有：`SCIENTIFIC_DEVIATION`、`UNRESOLVED_VALIDITY_THREAT`、
`INCOMPLETE_FIXED_DENOMINATOR`、`RAW_TRACE_REPLAY_FAILURE`、`MODEL_BINDING_FAILURE`、
`FRESHNESS_CONTRACT_FAILURE`、`SERVER_EXECUTION_INTERRUPTED`。生成与验证命令为：

```bash
switchdoor-stage7b invalid-capsule \
  --invalid-report /SERVER/STAGE7B/state/invalid_report.json \
  --output /SERVER/STAGE7B/return/result_capsule.json

switchdoor-stage7b validate-capsule \
  --capsule /SERVER/STAGE7B/return/result_capsule.json
```

服务器只转达通过结构验证的 normal 或 invalid `result_capsule.json`。Normal capsule 必须来自上述
`formal-evaluate` 目录；`validate-*` 本身不证明 producer 身份。除 capsule 内登记的 bounded
`formal_run_receipt` 外，core source manifest、独立 formal run receipt 文件、roots、RGB、actions、
latents、raw traces、ledger、journal、其他 receipts、diagnostic rows、checkpoint、绝对路径、bootstrap
draws 和日志均留在服务器。
