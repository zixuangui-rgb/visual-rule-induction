# SwitchDoor C0 组合链路验收：服务器 Claude Code 执行交接

状态：**待服务器执行**

协议 ID：`switchdoor-c0-composition-acceptance-v1`

用途：A、B 已完成后的唯一最小集成验收；本文件是本次 C0 的唯一科学合同。

> 服务器 Claude Code：读完本文件后直接执行，不必再等待确认。遇到第 7、9 节的任一阻塞
> 条件时，按登记 status 处理并回传；不得自行改输入后继续。

## 1. 这次只回答一个问题

本合同的前提是服务器已经完成 A/B，且本次 invocation 能给出或唯一解析 A/B 正式 server-return
的路径与 SHA-256；当前 Git checkout 中的文档本身不是“已完成”的证据。在此前提下，实验 A
回答了：冻结 Reader 从真实 L1 事实历史得到的 verified typed rule，在固定 exact dynamics/
planner 下具有下游行为价值。实验 B 回答了：冻结 tiny predictor 在登记的 120-cell 有限语义表
内会消费 typed-rule channel。

C0 不重复 A 或 B，也不重新证明准确率。它只验收下面这条**实际数据流和失败处理**是否已经
接通：

```text
真实 L1 RGB/动作/下一 RGB
  -> factual EventLedger
  -> frozen Reader raw output
  -> parser + verifier
  -> RuleBelief
  -> frozen rule-conditioned effect predictor
  -> predictor-backed public-state planner
  -> 选择一个动作
  -> 环境执行一个真实动作并返回新 RGB
```

本次结果不是协议 C 的正式模型结果。它只决定：可以直接冻结并运行后续主实验，还是必须先
修复同一条组合 runner。

## 2. 明确不做

- 不训练、补训或更新任何权重；
- 不选择“最好 seed”、最好 checkpoint、最好 root 或最好 transition；
- 不读取新的 confirmation root，不重新运行 A/B confirmation；
- 不做置信区间、显著性检验、更多 roots、更多 seeds 或超参数 sweep；
- 不补 no-op/UNKNOWN 小面板，不因之前 seed 0 的 no-op miss 增加实验；
- 不把 exact dynamics 接回 learned planner 冒充 predictor；
- 不修改 A/B 的 `config/experiment.json`、源码、checkpoint 或既有正式结果；
- 不建立通用平台、服务或新训练包。

## 3. 运行前必须绑定的既有工件

优先从刚完成的正式服务器回传文档中解析路径，不得仅按文件修改时间挑选。若仍需搜索，必须
找到唯一一组彼此一致的正式工件；有歧义就停止，不能猜。

必须绑定并在结果中记录：

1. 当前 C0 handoff 的源码 commit，以及正式 A/B 运行所绑定的源码 commit（若回传中有记录）；
   二者可因本次纯文档 commit 不同，Git 是否 clean 也不是硬门；
2. A 的 confirmation freeze manifest、完成 receipt、score/raw rows、训练 manifest；
3. A 的 seed `0,1,2` 最终 Reader adapter 目录及 training receipt；
4. Qwen3.5-9B 实际 base model 路径与 freeze 中的不可变 identity；
5. B 的 `experiment_b_manifest.json`、`finite_table_predictions.jsonl`；
6. C0 实际使用的 B seed `0,1,2` 三个 `rule_conditioned.pt`；rule-blind 已由正式 B 验收，C0
   不重复推理；
7. A/B 共用的 scientific config/implementation identity，以及各 manifest 已登记的 hash。

绑定检查至少包括：

- A adapter tree 与 freeze/training manifest 的 seed/hash 一致；
- B checkpoint 的 SHA-256、semantic-space identity、arm 和 training seed 与 manifest 一致；
- `load_checkpoint` 后三个 conditioned checkpoint 均为 `rule_conditioned=true`；
- A/B 的 seed 都恰为 `[0,1,2]`，同一 C0 row 必须使用同 seed 的 Reader 与 B checkpoints；
- 所有模型参数处于 frozen/eval 状态；运行期间 optimizer step 与梯度更新均为 0。

A 还必须闭合 `freeze_id: freeze -> rows + assays -> confirmation receipt -> score`：receipt/score
登记的 rows、assays、run ID 与实际文件 hash 一致，training manifest、prompt、adapter、config 和
implementation identity 与 freeze 一致。B 必须验证 manifest status、120 个 semantic cells、840
行 raw predictions 及唯一 `(arm, seed, cell_id)` 身份；raw-row hash、逐行 checkpoint identity、
server-return/manifest 中的完整 conditioned/blind 结果必须彼此一致。C0 只对实际消费的三个
conditioned 文件重新 rehash/load，并核对其 checkpoint metadata 中的 protocol/arm/config/
implementation/semantic/training recipe 和实际 seed。不要新增第二份 A/B manifest。

不要因为服务器绝对路径、CUDA、dtype、attention backend、GPU 数量或缓存位置不同而判无效；
这些只需写入 runtime binding。若找不到唯一正式工件，输出 `C0_INVALID` 并令
`invalid_reason=ARTIFACT_BINDING`；不要重训 A/B。

## 4. 固定设计与分母

本次不是抽样性能实验；6 条是接口验收单元，不是 6 个统计独立样本。

| 项目 | 唯一登记值 |
|---|---|
| root | `registry("development")[0]` |
| D4 | `("identity", "identity", "identity")` |
| mapping twins | `SAME_COLOR`, `CROSS_COLOR` |
| model seeds | `0,1,2` |
| checkpoint pairing | Reader seed `s` + B conditioned seed `s` |
| C0 rows | `1 root × 2 mappings × 3 seeds = 6` |
| Reader calls | 每 row 只在 L1 红开关真实 informative event 后调用 1 次；共 6 次 |
| decoding | temperature 0、max new tokens 128、单次 120 秒硬超时、semantic retries 0 |
| learned planner rollout | L2 只选择并执行第一个真实动作，不以成功通关作为验收条件 |
| 运行顺序 | seed `0→1→2`，每 seed 内 `SAME_COLOR→CROSS_COLOR` |

root 必须在任何模型输出被查看前由上述 selector 解析并写入 binding。两种 mapping 使用完全相同
的 materialized public layouts；不得用 C0 结果改 root、D4、查询状态或 run order。
row ID 固定为 `c0_s{seed}_{same_color|cross_color}`，六个 ID 在运行前全部写入 binding。

Reader inference 直接复用正式 A 已绑定并实际运行的 base-model/adapter 加载与 120 秒 query
timeout wrapper；不要为这 6 次调用再发明一套 supervisor。若服务器正式 A 的环境封装需要原样
复用，其路径/hash 写入 binding。

### 4.1 先冻结 runner，再看模型输出

完成 artifact 绑定和 runner 实现后、第一次 Reader 调用前，必须先原子写出不可变的
`runtime_bindings.json`。它记录本文件的 `c0_contract_sha256`，并对 protocol、contract、runner、
root、D4、6 个 row identities 和全部 A/B artifact identities 的 canonical JSON 计算
`c0_binding_id`。runner hash、root/query selector、action 枚举顺序和下面的 effect adapter 都是
该 binding 的一部分：

被哈希内容单独命名为 `binding_payload`，不含 `c0_binding_id` 自身；`c0_binding_id` 等于
`sha256(canonical_json(binding_payload))`。canonical JSON 使用 UTF-8、递归 key 排序、紧凑
separators、禁止 NaN；`c0_contract_sha256` 是本 Markdown 原始 bytes 的 SHA-256。

```text
NO_CHANGE -> imagined state 不变
OPEN_RED  -> 仅把 imagined red_door_open 置 true
OPEN_BLUE -> 仅把 imagined blue_door_open 置 true
```

这三个 effect 都不得关闭已经打开的门。若之后确认 runner 不符合本文件，只能保留原失败目录、
记录修复 diff，在**新输出目录**写入新 binding，并完整重跑同 6 条；禁止根据模型 outcome 改
planner 语义。

`runtime_bindings.json`、每条 trace、summary 和 human return 都必须携带相同的
`c0_binding_id`；不同 ID 的文件不得混合回传。

全局 qualification query 可在 evaluator 域从已选 root 的 frozen renderer/public parser 预构造，
但预构造 frame 不得进入 Reader 或任何提前的 learned call；binding 只保存其 public hash、语义
query 与 exact headroom。每条真实 row 合法进入 L2 后，实际初始 RGB hash 必须与该预绑定 hash
一致，随后才允许把 query 交给 predictor。

若 artifact resolution 在模型运行前失败，也要写一个 `binding_complete=false` 的 immutable
failure binding：缺失字段显式为 `null`，`c0_binding_id` 对 contract、attempted candidates 和失败
证据计算。随后写空 trace、INVALID summary 和 human return；不得为了凑齐 identity 伪造路径。

### 4.2 两个确定性 routing self-tests

在正式 6 行之前运行两个不调用 learned Reader、也不计入模型结果的单元级 self-test：

1. `KNOWN_SENTINEL`：使用 binding 中的 L2 parsed initial state，注入固定
   `TypedRule.SAME_COLOR`，以 `ExactNextControl` 作为带调用计数的 deterministic stub；必须断言
   planner predictor request `>0`、产生 plan，且 factual ledger/RuleBelief 前后完全相等；
2. `UNKNOWN_SENTINEL`：使用同一起点注入 `UNKNOWN`；必须断言 planner predictor request `=0`、
   `decision_source=UNKNOWN_FALLBACK`，且 ledger/belief 前后完全相等。

另外在 KNOWN self-test 中，对 seed `0,1,2` 的三个真实 frozen conditioned checkpoint 各执行一次
预绑定 query template + 固定 sentinel rule 调用：只断言调用成功、返回合法 `DoorEffect`、response
被同一 effect adapter 消费且未写入 fact/belief；不要求 prediction 正确、翻转、产生 plan 或动作。
这三次 tiny-MLP interface calls 不计入 6 行，也不计入 `rows_reaching_predictor_backed_branch`。

self-test 只验收路由，不评价 checkpoint 输出；结果写入 `c0_summary.json`。这样即使 6 条真实
Reader rows 都产生模型失败，也不会把模型性能误当成 runner 是否接通的判据。

## 5. 每条 row 的执行方法

### 5.1 用真实 L1 交互产生事实证据

1. 以选定 root 的 identity materialization 建立 same/cross twin。
2. 环境内部持有 true mapping；Reader、predictor、planner 不得接收该字段。
3. 从 L1 初始真实 RGB 用冻结 `PublicRGBParser` 恢复 public layout/state。
4. 只用公开几何的 `movement_plan` 到达红开关；每一步必须在真实环境执行，并由前后 RGB 生成
   factual event。
5. 在红开关真实执行一次 `INTERACT`，由真实下一 RGB 得到 `OPEN_RED` 或 `OPEN_BLUE` event。
6. 仅此时用完整 factual ledger 调用一次对应 seed 的 frozen Reader；raw output 先严格 parse，
   再经现有
   `verify_proposal`/`RuleBelief.apply`，不得自动修复、替换或用 true mapping 校正。
7. 不再调用 Reader。依据交互后的真实 RGB/public state，用 `movement_plan` 走到 L1 goal；所有
   动作继续真实执行并写入 factual ledger。WIN 后调用现有 `advance_level()` 得到 L2 初始真实 RGB。

Reader 错误、`UNKNOWN`、格式错误或 timeout 都要保留在该 row，不删除、不换 seed、不重试。
L1 probe 后到 goal 的路径只消费公开可见几何与真实门状态，不读取 belief 或 true mapping；其
作用只是合法进入同一真实 episode 的 L2，不计作性能结果。若公开路径不能完成，按 runner/
environment contract 问题进入 REPAIR，不得直接跳到 L2。

### 5.2 构造唯一的 rule-sensitive 资格化查询

对 L2 的初始真实 RGB 做 public parse。查询必须在查看任何 learned output 前按下式构造：

```text
从 L2 parsed initial state
  --仅用公开几何 movement_plan--> 红开关位置的 query state
query action = INTERACT
query doors = 初始两门关闭
qualification_query_template 不含 typed rule
```

移动到 query state 的过程是一个**未执行的、公开几何构造**，只能进入 predictor/planner 的
imagined-state trace，不能写入 factual ledger。该 public state/action template 在六条 row 中
完全相同，因此必须在
第一次模型调用前全局构造一次、写入 binding，并用 `exact_consequence` 分别代入 `SAME_COLOR`
与 `CROSS_COLOR`。两者必须不同；否则立即停止且不可临时另选 transition。若是 query 构造偏离
本文件，进入 REPAIR；若冻结源码中的已登记 open-only 语义本身已与本合同不相容，进入
`C0_INVALID`/`SCIENTIFIC_CONTRACT`。

当 verified belief 为已知规则时，逐 row 构造 `qualification_predictor_input =
qualification_query_template + verified_typed_rule`，把 belief 原样写入同 seed 的 frozen
rule-conditioned predictor，并保存 input identity、实际序列化输入、编码向量与 prediction。全局
exact SAME/CROSS
只作确定性 headroom reference，不用于替换 learned output。rule-blind 与 zero-mask 已由正式 B
承担，本次不重复，避免把组合验收变成第二个 B。

若 verified belief 为 `UNKNOWN` 或 Reader 调用失败，禁止把 oracle rule 填入 `PredictorInput`。
该 row 写为 `MODEL_ABSTENTION_BEFORE_PREDICTOR`，随后进入第 5.4 节的公开 UNKNOWN fallback。

### 5.3 最小 predictor-backed planner

在服务器输出目录的 `runner/run_c0_composition_acceptance.py` 实现一个小 wrapper，保留源码并
记录路径/hash；复用现有类型和 checkpoint loader，不修改 `src/switchdoor_ab/`。planner 只需要
支持本次 L2 的一步决策：

- 起点的 layout/state 必须来自 L2 初始 RGB parser；
- `learned_step(state, MOVE_*)` 只调用现有 rule-independent public geometry transition；实现时可
  对 MOVE 使用任意固定 `Rule(SAME_COLOR)`，但必须断言没有执行 `INTERACT`；
- `learned_step(state, INTERACT)` 从该 imagined public state 直接构造 `PredictorInput`（不要伪造
  一次新的 RGB parse），必须调用同 seed frozen conditioned checkpoint；predictor 只接收 switch color、
  两个 door-open bits、`INTERACT` 和 verified typed rule；
- `NO_CHANGE` 返回原 state；`OPEN_RED` 只令 `red_door_open=True`；`OPEN_BLUE` 只令
  `blue_door_open=True`。其他字段保持不变，open-only 门永不关闭；
- BFS 按现有 `ACTIONS` 枚举顺序展开，跳过 no-op 与 seen state，以 agent 到达公开 goal 为终止；
- 保存所有 expanded candidates、predictor requests/responses、选择的 plan 和首个动作；
- imagined successor 绝不能写回 factual ledger 或 RuleBelief。

禁止在 learned branch 中调用 `shortest_plan_from_state(..., typed_rule)` 或直接用 true mapping 推导
开门结果；那会绕过 predictor。exact helper 只允许用于资格化 headroom/reference 和离线审计，
不能生成 learned branch 的 plan。

### 5.4 执行一个真实动作与失败分支

- 若 predictor-backed planner 返回 plan，执行其第一个动作；
- 若 Reader 为 UNKNOWN/失败，或 predictor-backed planner 因 learned output 找不到 plan，使用
  现有 `choose_action(..., TypedRule.UNKNOWN, events=())` 的 L2 公开 fallback 选择一个动作；
- 若 fallback 也无法给出动作，保留显式 `NO_ACTION` model outcome；不要注入 oracle action；
- 有动作时只在真实 L2 环境执行这一个动作，保存 action、前后 RGB hash、public status 和由
  parser 得到的 factual event；没有动作时保存完整失败上下文。

模型预测错误、输出不翻转、找不到 plan、走 fallback 或 `NO_ACTION` 都是有意义的负结果，不能
导致换输入或增加实验。

## 6. public/private 防火墙

每条 trace 必须能直接证明：

- Reader 实际输入只有 `Event.to_model_dict()` 序列；
- predictor 实际输入只有 `switch_color`、两个 public door-open bits、candidate action 和 verified
  typed rule；
- planner 的 layout/state 来自 public RGB parser，true mapping 不进入 learned branch；
- root/split/D4/seed/checkpoint path 只用于 runner provenance，不进入模型输入；
- true mapping 只存在于环境实例与 scorer/reference 域；
- predicted successor 与 factual event 使用不同字段/类型，prediction 从未更新 ledger/belief；
- exact-next、oracle action、未来 RGB 和 confirmation 数据未进入 learned decision。

建议在 runner 中把每一次模型调用的**实际序列化输入**写入 trace，而不是只写“已检查”。

## 7. 固定失败语义

| 类别 | 如何处理 | 是否阻止进入主实验 |
|---|---|---|
| Reader UNKNOWN/格式错/timeout | 留在对应 row，走公开 fallback | 否 |
| Reader loader/device/process/OOM exception | `C0_REPAIR_RUNTIME_AND_RERUN_SAME_SIX` | 是，完成前不能 GO |
| 合法 `DoorEffect` 但语义预测错误、无输出翻转、planner 无 plan | 留在对应 row，走 fallback 或 `NO_ACTION` | 否 |
| predictor loader/inference exception、OOM、非有限 tensor 或非法返回类型 | `C0_REPAIR_RUNTIME_AND_RERUN_SAME_SIX` | 是，完成前不能 GO |
| seed 0 no-op miss | 只在背景中注明，不追加测试 | 否 |
| CUDA/OOM/进程崩溃/路径问题 | `C0_REPAIR_RUNTIME_AND_RERUN_SAME_SIX`；修环境后原样重放并登记 incident | 是，完成前不能 GO |
| trace 缺字段、prediction 写入 fact、planner 绕过 predictor | 只修 runner，重跑同 6 条 | 是，修复前不能 GO |
| artifact/hash/seed 绑定错误 | `C0_INVALID`，reason=`ARTIFACT_BINDING` | 是 |
| oracle/private/confirmation 泄漏 | `C0_INVALID`，reason=`SCIENTIFIC_CONTRACT` | 是 |
| root/transition/分母根据结果改变 | `C0_INVALID`，reason=`SCIENTIFIC_CONTRACT` | 是 |

基础设施恢复只能重复完全相同的注册 request，并写 incident；不得把模型 timeout 当基础设施事故
无限重试。若 runner 需要修复，只允许修接口/序列化/落盘，不得改变 6 条科学输入。修复后完整
重跑同 6 条；不要增加第二套验收。

## 8. 必须产出的四个文件

创建一个新的、非覆盖输出目录，例如：

```text
artifacts/c0_composition_acceptance_<UTC_TIMESTAMP>/
```

目录内只要求以下四个正式文件；日志可放 `logs/`，不另造结论文件。

### 8.1 `runtime_bindings.json`

至少包括：protocol ID、`c0_contract_sha256`、`c0_binding_id`、源码 commit、root ID、D4、run
order、全局 qualification query/headroom、base model identity/path、A server-return/freeze/receipt/
score/rows/assays/training-manifest 的路径与 hash、三个 adapter 路径与 tree hash、B server-return/
manifest/raw predictions 的路径与 hash、三个 C0-used conditioned checkpoint 路径与 SHA-256、
Python/CUDA/PyTorch/Transformers/PEFT、device/dtype、runner 源码路径与 hash，以及模型运行前已经
确定的环境适配。

该文件必须在第一次模型调用前完成并保持不可变；运行中的 outcome、self-test 和 incident 写入
summary/trace，不回写 binding。

### 8.2 `c0_composition_traces.jsonl`

GO 时必须恰好 6 行且 identity 唯一。若在运行前或中途进入 REPAIR/INVALID，文件可以是 0–6 行
已真实观察到的部分结果，但禁止用占位 row 伪造 `observed_rows=6`。每个已观察 row 至少包含：

```text
protocol_id, c0_binding_id, row_id, root_id, split, transforms, mapping_twin, model_seed,
reader_adapter_identity, conditioned_checkpoint_identity,
l1_public_observation_hashes, factual_events,
reader_calls[{point, serialized_input, raw_output, parsed_proposal, verification,
              belief_before, belief_after, elapsed_seconds, outcome}],
verified_typed_rule,
l2_initial_public_rgb_hash, qualification_query_template_id,
qualification_predictor_input_id, qualification_encoded_input, qualification_prediction,
planner_expansions, qualification_predictor_request_count, planner_predictor_request_count,
predictor_requests[{call_site, serialized_input, prediction}],
selected_plan, decision_source, selected_action,
real_l2_transition, prediction_written_to_fact=false,
private_fields_seen_by_reader=[], private_fields_seen_by_predictor=[],
model_outcome, infrastructure_incidents, trace_status
```

模型异常字段可以为 `null`，但 row 不能缺失；异常原因写入 `model_outcome`。本次只有 6 行，
上述字段直接写入 JSONL，不增加 blob/sidecar 层。

枚举固定为：Reader outcome = `ACCEPTED_KNOWN | ACCEPTED_UNKNOWN | REJECTED | FORMAT_ERROR |
TIMEOUT | INFRASTRUCTURE_ERROR`；decision source = `PREDICTOR_BACKED | UNKNOWN_FALLBACK |
PREDICTOR_NO_PLAN_FALLBACK | NO_ACTION`；trace status = `COMPLETE | MODEL_FAILURE_RETAINED |
INFRASTRUCTURE_INCOMPLETE | CONTRACT_INVALID`。`model_outcome` 是按 reader/predictor/planner/
action 分栏的对象，不是
自由文本。UNKNOWN 分支中 qualification input/prediction 为 `null`，但仍引用 binding 中的全局
headroom query。

### 8.3 `c0_summary.json`

必须包含：

- `protocol_id`、`c0_contract_sha256`、`c0_binding_id`；
- `status`：第 9 节三个值之一；`C0_INVALID` 时另写 `invalid_reason`；
- `registered_rows=6`、实际 `observed_rows`、实际 mapping/seed coverage；GO 必须
  `observed_rows=6`，REPAIR/INVALID 写实际 `0–6`（可以是 6），绝不得人为减小；
- artifact、denominator、headroom、input firewall、prediction/fact separation、
  predictor-in-planner instrumentation、real-action receipt 各项检查；
- `KNOWN_SENTINEL`/`UNKNOWN_SENTINEL` routing self-test，以及三 seed
  `conditioned_checkpoint_adapter_selftest` 结果；
- `rows_reaching_predictor_backed_branch`（严格定义为 `planner_predictor_request_count>0`），以及
  Reader/predictor/planner/fallback 的**描述性** outcome counts；qualification call 不计入该值；
- immutable binding 与 trace 文件 SHA-256，以及 trace schema/identity uniqueness 检查；
- 允许的 runtime adaptations、incidents、未解决风险；
- `performance_gate_applied=false`、`confidence_interval_computed=false`。

每个结构检查写成 `{status: PASS|FAIL|NA, evidence: ...}`。另外记录 Reader/B 模型
`training_mode=false`、显式冻结后的 `requires_grad_parameter_count=0`、`optimizer_steps=0`；B 模型
校验 checkpoint 后调用 `requires_grad_(False).eval()` 并在 `torch.inference_mode()` 下推理，
checkpoint 文件 hash 在运行前后必须不变。

### 8.4 `C0_SERVER_RETURN.zh.md`

这是唯一给人的回传，控制在约 1–2 页，顺序固定：

1. 最终状态与 `c0_binding_id`；
2. 实际绑定的 A/B 工件；
3. registered/observed 分母和 mapping/seed coverage；
4. 结构检查表；
5. 模型 outcome 的描述性计数，不做显著性解释；
6. incidents/适配；
7. 四个正式文件的绝对路径；列出前三个机器文件的 SHA-256，不在文件内部写自身 hash；
8. 按第 10 节给出唯一下一步。

不要只返回截图；原始 JSON/JSONL 必须保留并可重放。

## 9. 唯一判定规则

### `C0_GO_TO_PROTOCOL_C_FREEZE`

同时满足：

1. 正确绑定全部冻结 A/B 工件，seed/checkpoint/identity 无歧义；
2. 固定 6 行全部存在且可追溯，失败也留在原分母；
3. 唯一 development root、identity D4、twins、查询和 run order 均按本文件生成；
4. exact SAME/CROSS reference 证明登记 query 有 rule-sensitive headroom；
5. actual serialized inputs 证明无 oracle/private/confirmation 泄漏；
6. known-belief learned branch 的 planner transition 由 conditioned predictor 产生；UNKNOWN/失败走
   明示 fallback，绝不静默注入规则；
7. prediction 未污染 factual ledger/belief，真实动作/`NO_ACTION` 均有 receipt；
8. 两个 routing self-test 与三 seed conditioned-checkpoint adapter self-test 均通过，且所有
   基础设施 incident 已闭合。

**不要求** Reader 正确、predictor 正确、conditioned 优于 blind、输出发生翻转、planner 找到 plan、
动作成功或某个完成率/效应阈值。不能因为负结果把 GO 改成性能 NO-GO。

### `C0_REPAIR_RUNTIME_AND_RERUN_SAME_SIX`

A/B 工件与科学输入有效，但服务器环境、headroom query 构造或 runner 的接口、序列化、
predictor 路由、原子落盘、self-test 或 trace 不完整。只修环境/runner 对本文件的可证明偏差，
保留 diff，并在新目录重跑原样 6 行。不要改 root、模型、query、seed、分母或增加 assay。

### `C0_INVALID`

无法唯一绑定已完成工件，或存在 hash/seed 错配、oracle/private/confirmation 泄漏、选择性输入、
分母变化、权重更新，或冻结科学语义本身使登记 query 无 rule headroom 等有效性错误。停止并
回传证据；同时把 `invalid_reason` 写成 `ARTIFACT_BINDING` 或 `SCIENTIFIC_CONTRACT`，不用新实验
掩盖。

## 10. 结果允许支持的结论与下一步

若为 `C0_GO_TO_PROTOCOL_C_FREEZE`，唯一下一步是：

> 不再做新的小实验；基于已验证的组合接口，直接撰写并冻结协议 C 的主实验问题、arms、fresh
> confirmation roots、固定分母、主指标和 claim boundary，然后完整运行主实验。

C0 只能表述为：“C0 runner 通过结构审计；6 行中有 `N/6` 实际进入 predictor-backed learned
branch，其余按登记失败分支处理。”若 `N=0`，不得改写成冻结 A/B 模块已实际跑通 learned
主链路。它不能表述为：

- 协议 C 已经成功；
- learned predictor 已提高通关率；
- 完整端到端 learned system 已被正式验证；
- JEPA、世界模型、开放规则发现、ARC-AGI-3 能力或未见分布泛化已经成立。

服务器最终回复用户时，只需给出：最终 `status`、`C0_SERVER_RETURN.zh.md` 的绝对路径与最终
SHA-256，以及 `c0_summary.json` 的绝对路径；不要在聊天中复制大段日志。这样避免回传文件
内部出现自引用 hash。
