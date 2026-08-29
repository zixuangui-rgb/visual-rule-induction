# Stage 6 有限结果胶囊

服务器原始数据不能回传。合同有效时，正式结果只能由本包 scorer 从完整 frozen binding、model-free
challenge、trajectories、execution receipts/journals 与 execution audit 生成；合同无效时，只能由
`invalid-score` 生成一个闭集原因结果。二者随后都必须经 `capsule` 投影为 canonical bounded capsule。
手工汇总、终端截图、最好 lineage 或单个例子不能替代它。

Capsule 是“服务器内部已完成登记重放”的有限证明摘要，不是接收端对 raw 数据的独立复现。Capsule 外只
允许补充一句实际运行环境摘要、deviation/incident 数量和 scorer 报告的 capsule SHA-256。

## 1. 身份与冻结绑定

Valid capsule 只包含非路径 identity/digest，并重新读取、重放及绑定九个 source artifacts：

- schema、protocol ID、config SHA 与 Stage 6 source digest；
- formal freeze、root manifest、schedule、exact challenge、raw roster 与 execution audit 的 source receipts、
  source-score digest 与 capsule 自身身份；
- Stage 5 与 Stage 4B qualified-capsule receipt hashes；它们与 scientific-freeze receipt 传递绑定
  Protocol C、Reader adapters/prompt/tokenizer、V-JEPA/P0/V2 及三条 Stage 6 lineages，不在 capsule 中
  再展开服务器来源细节；
- 所有组件 `optimizer_updates=0`；
- 唯一 result state 与 source-score digest。

九个来源恰为 scientific freeze、Stage 5 qualified capsule、Stage 4B qualified capsule、root manifest、
formal schedule、execution receipt、trajectory rows、exact-headroom rows 与 formal score 实际使用的
execution audit。CLI 中后七项虽然为 parser-level optional，但 valid score 下全部必需；缺一、audit 内容
与 score incident counts 不一致或任一来源无法重放时均拒绝，不得降级为部分 capsule。

不得包含服务器绝对路径、文件名展开、模型 cache 位置或能够定位个人/机器的信息。

## 2. 执行完整性

有效 capsule 必须给出配置定义的 expected/observed aggregate，并由 scorer 校验：

- 64 canonical roots、384 paired blocks、1536 full-episode trajectories 是否完整且 key 唯一；
- two mapping twins、three lineages、four arms、three sequential levels、uniform/skew prior strata、D4 与
  arm-position balance 是否符合 frozen schedule；
- fresh canonical pair/composite identity exclusion、可解性、mapping-twin public-observation symmetry 与 exact
  challenge audit；
- 每个 arm 独立 engine clone、关间 ledger/belief carry、每步真实 action→RGB→event→replan；
- 每条非 oracle trajectory 最多一次 Reader acquisition；完整 ledger 与“同关内以首次决定性事件结尾的
  最近至多 3 条事件”Reader-visible window 分离，后续 informative event 不重问；
- Online/blocked 只在首次决定性事件+prompt bytes 相同时共享 Reader receipt，分叉后不共享；
- Reader/planner allowlists、real-event-only update、blocked update firewall、reactive no-exact-bypass、
  prediction/factual separation、scalar-only belief aggregation、no latent averaging/no recursive rollout；
- Execution receipt 与 raw trajectory roster 的绑定；first-result journal 本体和 leaf 数不进入 capsule；
- trajectory replay 的 action、real transition、event、belief transition、route、status、cost 与 cap 一致；
- scientific deviations、resolved/unresolved infrastructure incidents 与 model-outcome failures 的严格计数。

Runtime-dependent Reader/JEPA call 数不是独立统计分母；可报告总调用/状态计数用于完整性，但不得把它们
冒充环境样本量。Fixed denominator 不完整、泄漏、错绑定或 scientific deviation 只能产生
`INVALID_EXECUTION_CONTRACT`。

## 3. Model-free continuous headroom

只报告 exact challenge 的有限 root-level aggregate：

- expected/observed root 数与完整性布尔量；
- exact update-disabled (`exact_reactive`) − exact update-enabled (`exact_online`) correction headroom
  estimate 与登记 paired-bootstrap CI；
- estimate 是否大于零、CI lower 是否大于零；
- 明确 `formal_arm=false`、`model_result=false`、`used_for_root_selection=false`。

不得返回 exact per-root rows、oracle paths 或逐动作 traces。Exact estimate 不大于零对应
`INDETERMINATE_NO_CONTINUOUS_HEADROOM`；estimate 为正但 CI lower 不大于零，在更高优先级机制状态均
通过时进入 `VALID_INCONCLUSIVE`。

## 4. Reader、belief 与 JEPA 机制 aggregate

只允许返回有限计数/比例，不返回 event、prompt 或 raw output：

- Reader 的 `accepted_known`、`accepted_known_blocked`、`accepted_unknown`、`rejected`、
  `format_error`、`timeout` 与 infrastructure failure counts；
- Online/blocked 共享首次 raw receipt 的 eligible/actual counts，以及分叉后禁止共享检查；
- online accepted-update 数、all-arm accepted-update 数、real-event-grounded 且 evaluator-side correct 的
  all-arm 数量，以及二者是否完全闭合；
- wrong-skew online rows 总数、在第一条 accepted decisive event 后恢复的数量与 all-recovered boolean；
- 三条 lineage 中在 belief 更新后出现 conditioned-vs-blind action influence 的数量；
- predictor/readout invalid/no-plan、public fallback、cap 与 episode-failure counts。

这些量只定位 Reader update、belief recovery 或 JEPA action coupling 的失败原因，不替代 primary endpoint。
不得输出逐 root、逐 event、逐 prompt-signature 或逐 Reader sample 数组。

## 5. Formal 行为结果

Capsule 必须包含：

- 四个 arms 的 root-level `episode_penalized_primitive_action_cost` mean；
- primary `blocked_episode_cost_minus_online_episode_cost` estimate 与 prior-stratum root-first paired
  percentile-bootstrap CI；
- exact 与 primary estimate/CI 的资格布尔量；
- 三条 lineage 的 primary 正向数量及 primary effect 的 min/median/max，不附 lineage IDs 或逐 root 值；
- `reactive_minus_online`、`online_minus_oracle` 的预注册 aggregate diagnostics；
- uniform 与 skew 两个事前 strata 的有限 primary aggregate，明确标记 diagnostic/non-primary；
- fixed denominator、grounded/correct update、wrong-skew recovery、post-update action influence 与 all-lineage-positive
  的全部资格布尔量；
- 唯一 result state 与对应的 frozen claim-boundary code。

即使 Reader 全部失败、online 更差、CI 跨零或某条 lineage 为负，也必须在完整分母上生成 capsule。唯一
状态按以下固定优先级：

1. `INVALID_EXECUTION_CONTRACT`；
2. `INDETERMINATE_NO_CONTINUOUS_HEADROOM`；
3. `ONLINE_BELIEF_UPDATE_FAILED`；
4. `JEPA_BELIEF_ACTION_COUPLING_FAILED`；
5. `VALID_NO_ONLINE_CORRECTION_GAIN`；
6. `VALID_INCONCLUSIVE`；
7. `UNSTABLE_CONTINUOUS_BELIEF_LOOP`；
8. `QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION`。

状态的精确判定公式由 `config/experiment.json` 与 scorer 实现共同锁定，不能由服务器 Agent 或接收端
手工改写。

所有 root-first CI 只解释登记的 64 个 composite roots；不得把 capsule 扩写成独立 L2/L3 topology
超总体结论。由于 Stage 6 新增了 Stage 4B qualification 范围之外的 route-fork 部署，阴性 composite
状态也不得手工归因为某一个组件失败。

## 6. Invalid capsule 的最小形式

若在正式统计前发现执行合同无效，先用 `invalid-score` 选择且只选择一个真实原因：

- `scientific_binding_contract_failed`；
- `execution_audit_contract_failed`；
- `formal_roster_contract_failed`；
- `trajectory_replay_contract_failed`；
- `exact_headroom_contract_failed`。

可读且符合 schema 的 execution audit 可以通过可选参数计入；audit 自身无效时应省略，不能伪造空 audit。
模型效果差、CI 跨零、update/coupling 失败或 lineage 不稳定不是合同无效，必须产生相应 valid result state。

Invalid `capsule` 只绑定 invalid score、scientific freeze 与 execution receipt，并接收 output；Stage 5/4B
capsules、manifest、schedule、trajectories 与 exact headroom 均不得作为未经验证的结果证据附入。若 freeze
或 execution receipt 不存在，则最小 invalid capsule 也无法形成，只能报告基础设施阻塞。

Invalid capsule 内容只能包含 identity/digest、`INVALID_EXECUTION_CONTRACT`、闭集 reason code、可用时的
严格 incident/deviation counts 与 `formal_metrics=null`。未闭合 denominator 只由 reason code 表示；禁止
把未验证的部分分数塞入 invalid capsule。

自由文本 traceback、路径、root/event identity 或原始输出不能作为 reason 值；详细诊断留在服务器。

## 7. Capsule 禁止包含

- root、source position、frame、cell、event、prompt、trajectory 或 action-trace identity；
- RGB、latent、successor latent/hash、逐样本或逐 root 数组、Reader 原始输出；
- checkpoint/cache/log/runtime/journal 的绝对路径或文件内容；
- 完整 seed 列表、bootstrap draws、job/host/user identity；
- traceback、自由文本模型错误或不受 schema 限制的备注；
- 未登记 subgroup、挑选出的最好 lineage 或手写性能声明。

允许返回三条登记 lineage 的有限 min/median/max 与正向数量，因为稳定性是 qualification 的一部分；不得
返回 lineage-by-root 展开。

## 8. 接收端可作出的声明

只有状态为 `QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION` 时，接收端才能声明：服务器内部 scorer
表明，在本协议的 fresh、确定性、完全可见、closed two-rule 三关 SwitchDoor 中，冻结 Reader/verifier
的真实反馈修正与冻结一步 Action-JEPA 组成连续回路后，相对阻断同一 update 降低了完整 episode action
cost，并在三条冻结 lineage 上方向一致。

其他状态只能按其闭集含义报告：合同无效、challenge 无正 headroom、online belief update 未完成、JEPA
action coupling 未出现、有效但无收益、有效但不确定，或总体阳性但 lineage 不稳定。

任何状态都不能升级为开放规则发现、概率校准、raw-RGB LLM 感知、verifier 错误认证后的恢复、JEPA
组件必要性、多步 latent planning、联合训练或一般 ARC-AGI-3 能力。
