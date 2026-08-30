# Stage 7 有限结果胶囊合同

服务器原始数据不能回传。Development 与 confirmation 结果只能由本包 scorer 从 frozen config、绑定
receipts、完整固定 roster、first-result artifacts 和 execution audit 投影成 canonical bounded JSON。
终端截图、手工表格、最好 seed/root 或部分运行不能替代 capsule。

Development/confirmation episode summaries 不可信；execution audit 必须由已 claim 的唯一 first-final raw
steps 在 exact environment 上逐步重算。重放还要核对独立 engine clones、冻结 checkpoint stacks 与恢复复用
语义，不能只验证 aggregate JSON 的内部一致性。

Capsules 只证明“服务器内部 scorer 已按登记合同完成检查”，不是接收端对 raw data 的独立重放。Capsule
外只允许附一句环境摘要、incident/deviation 计数和 digest。

## 1. Development capsule

Development capsule 只允许包含以下有限 aggregate：

- schema/protocol/config/source/freeze/development-roster/training-receipt/score/capsule digests；
- expected/observed roots、mappings、lineages、cells、episode rows 和 fixed-denominator boolean；
- Stage 6 bounded diagnostic 的 arm×level 汇总：nonprogress、self-loop、重复状态/动作、短循环、V2 margin
  和实际后续分叉的有限 count/rate/min/median/max；不含逐 root/action 数组；
- 每个登记 recipe 的 worst-lineage mean completed levels、worst-lineage full-episode completion rate、
  worst-lineage L2 cap rate、完整分母 L3 cap rate、root-first mean penalized cost；
- predictor/readout/controller 的描述性主效应与交互摘要，明确标记 exploratory development diagnostics；
- invalid model outputs、fallback、guard interventions、nonprogress、self-loop 和 short-cycle aggregate；
- 精确 selection criterion、selected arm ID、recipe complexity、development audit/source-receipt digests 与
  selection-lock SHA-256；
- scientific deviation 及 resolved/unresolved infrastructure incident counts。

Development capsule 不得包含 confirmation identity 或结果，不能产生 qualification claim。

## 2. Selection lock

Selection lock 必须由完整 development score 自动生成并绑定配置登记的字段。它只公开 selected arm ID、
scientific freeze、development checkpoint-stack manifest、development execution audit、必要 source digests 和
development execution source receipt、自身 SHA-256；不得包含逐 root 指标、最好案例或自由文本选择理由。

Lock 一旦生成不可覆盖。Confirmation generator 的首次运行和 roots 的首次 materialization 都必须晚于
lock。锁定 recipe 即使等于 baseline 或效果很差，也继续正式 confirmation。

## 3. Confirmation capsule 身份与完整性

Confirmation capsule 只包含非路径 identities/digests，并绑定：scientific freeze、upstream qualified
receipts、selection lock、unseen-topology root manifest、confirmation schedule、selected training receipts、execution
source receipt、raw trajectories 的 bounded digest、execution audit、formal score 与 capsule 自身。Raw
trajectories 本身始终留在服务器，不进入 capsule。

Scorer 必须验证 expected/observed aggregate、key 唯一性、每个 L2/L3 orbit 的历史未见性与跨 root 唯一性、split isolation、D4、mapping twins、
recipe lineages、三臂 engine clones、rule condition、checkpoint sharing、固定 cap、first-result semantics、
allowlists、real-history guard、no recursion 和 trajectory replay。任一科学绑定失败只能产生 invalid capsule。

每条 confirmation row 必须由 scorer 绑定 `arm_id`、`recipe_arm_id` 和 `rule_condition`：baseline 使用登记
P0/V2/stateless recipe 与 true rule；selected-true 使用 lock recipe 与 true rule；selected-wrong 使用同一
lock recipe/checkpoint 与 wrong rule。不得用名称相似或手工推断替代字段校验。

Valid confirmation capsule 构造时必须重新提供并验证同一 confirmation execution source receipt；只在
`source_receipts` 中手写一个 digest 不足以通过。Invalid capsule 仍只走第 6 节的最小闭集合同。

## 4. Formal performance aggregate

Confirmation capsule 必须给出：

- 三臂 root-first mean penalized cost、full-episode completion、completed-level 与逐 level cap aggregate；
- primary `baseline_true − selected_true` cost estimate 与登记 paired-bootstrap CI；
- mechanism `selected_wrong − selected_true` cost estimate 与 CI；
- L2 cap reduction estimate 与 CI；
- 三条 recipe-lineage 的 primary effect min/median/max 与 positive count，不返回 lineage IDs；
- selected-true 完整成功涉及的 distinct-root 与 distinct-lineage count，以及 distributed-success boolean；
- 三臂 invalid/fallback/nonprogress/self-loop/short-cycle/guard-intervention counts；
- fixed denominator、primary、stability、distributed success、L2 cap repair 与 rule sensitivity 的资格布尔量；
- 唯一 result state、claim-boundary code、source-score digest 与 capsule digest。

所有 CI 以 canonical roots 为独立单位；mappings、lineages、levels、steps 和 actions 不得增加 `n`。Capsule
不得暗示任意 80%/95% completion 阈值；配置中的 absolute distribution check 只排除单一偶然案例。

## 5. 唯一结果状态

Scorer 必须按配置优先级产生且只产生一个状态：

- `INVALID_EXECUTION_CONTRACT`；
- `VALID_NO_CONTROLLER_REPAIR`；
- `VALID_INCONCLUSIVE_CONTROLLER_REPAIR`；
- `UNSTABLE_CONTROLLER_REPAIR`；
- `PARTIAL_CONTROLLER_REPAIR_NO_COMPLETION`；
- `RULE_INSENSITIVE_CONTROLLER_REPAIR`；
- `QUALIFIED_CONTINUOUS_JEPA_CONTROLLER`。

精确布尔公式只读 `config/experiment.json` 和 scorer。模型分数低、零完成、CI 跨零、某 lineage 为负、
cap 或 wrong-rule contrast 不显著都必须归入相应 valid performance state，不能伪装成执行无效。

## 6. Invalid capsule

Invalid capsule 只包含 identities/digests、`INVALID_EXECUTION_CONTRACT`、一个 scorer 闭集 reason code、
可验证的 incident/deviation counts 和 `formal_metrics=null`。Reason code 只能从以下闭集选择：

- `scientific_binding_contract_failed`；
- `selection_lock_contract_failed`；
- `confirmation_roster_contract_failed`；
- `trajectory_replay_contract_failed`；
- `execution_audit_contract_failed`。

自由文本 traceback、部分性能、raw identities 或未验证 aggregate 留在服务器，不进入 invalid capsule。

## 7. Capsules 禁止包含

- root/source position、frame/state/event/action-trace identity 或逐样本数组；
- RGB、latent、successor latent/hash、raw score/logit 或 exact path；
- checkpoint/cache/log/journal/runtime 的绝对路径、host/user/job identity；
- seed 列表、bootstrap draws、training batches 或模型文件内容；
- 未登记 subgroup、挑选的最好 lineage/root 或手写能力声明。

允许返回 recipe-level development aggregate 与三条登记 lineage 的有限 min/median/max/positive count，因为
它们分别服务 selection 与 stability；不得展开 lineage×root。

## 8. 接收端可作出的声明

只有 `QUALIFIED_CONTINUOUS_JEPA_CONTROLLER` 支持协议登记的有限阳性声明。其他状态只能报告：合同无效、
没有 repair、效果不确定、跨 lineage 不稳定、成本部分改善但没有分布式完成/L2 cap repair，或缺少规则
敏感性证据。

任何 capsule 都不能升级为 LLM/Reader、belief correction、开放规则发现、多步 latent planning、单因素
因果归因、V-JEPA representation learning、其他环境或一般 ARC-AGI-3 能力证据。
