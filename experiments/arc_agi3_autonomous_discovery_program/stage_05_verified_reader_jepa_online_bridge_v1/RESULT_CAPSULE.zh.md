# Stage 5 有限结果胶囊

服务器原始数据不能回传。正式结果只能由本包 scorer 从完整 raw acquisitions 与 decision
rows 生成一个有限 capsule；手工汇总、终端截图或只摘最好 stack 不能替代它。

若执行合同在产生正式统计前已经失败，`INVALID_EXECUTION_CONTRACT` capsule 只包含登记的
有限原因码、严格 incident 计数和空 source-receipt map；下列完整结果字段仅适用于通过执行
合同验证的有效 capsule。

## Capsule 必须包含

### 1. 身份与绑定

- protocol ID、config SHA 与 Stage 5 source digest；
- Protocol C freeze、score、completion confirmation receipt，以及 Experiment A Reader
  base/adapter 三 seed 的非路径 identity；
- Stage 4B selection identity，以及 P0/V2、6 个 JEPA stacks 和 paired blind 的非路径绑定摘要；
- Bridge/formal Reader execution receipts、Bridge/formal JEPA decision execution receipts、
  execution audit、raw rosters、独立 JEPA replay 与 capsule 的绑定摘要；
- optimizer updates 必须为零。

### 2. 执行完整性

- Bridge 与 delayed 各类 expected/observed fixed denominator；
- fresh-root 隔离、四臂 acquisition sharing、Reader/planner allowlist、checkpoint pairing、raw key
  唯一性和 scorer 重算的布尔结果；
- Reader timeout/format/rejection/`UNKNOWN`，JEPA 非有限/无动作，以及 penalty 总计；
- Reader 与 JEPA 的首次结果 journal 均完成逐稳定 key 的 claim/final 绑定；journal 本体不进入
  capsule；
- scorer 使用 runtime 中冻结的 `execution_state_root` 核对实际 journal leaves；capsule 只绑定
  runtime config digest，不暴露该服务器路径；
- infrastructure failure、scientific deviation 和未解决 incident 数量；
- action-level replay 是否一致，以及 bitwise row、predicted-successor hash 和最大有限 score
  drift 的诊断摘要；后三者不是独立有效性门；
- 是否完成全部 `64 roots × 2 mappings × 4 arms × 6 JEPA stacks = 3072` 条正式
  decision rows，以及 `64 × 2 × 3 Reader seeds × 2 query points = 768` 次 unique Reader
  calls；不能只给成功率或把复用调用重复计数。

### 3. Bridge census

只报告 6 个登记 cells 的 aggregate：verified→conditioned、unknown→paired-blind、oracle/exact
identity、动作 schema 和 failure counts。明确标记 `interface_census_only=true`、
`included_in_primary=false`、`promotion_eligible=false`；不得给伪装成总体推断的 CI。

### 4. Reader 与路由诊断

- pre-feedback 与 post-feedback 的 outcome counts；
- `UNKNOWN/error/rejected → blind` 与 `accepted verified mapping → conditioned` 的路由计数；
- post-feedback verified mapping 的 evaluator-side correctness aggregate；
- normalized prompt-signature 级而非 root 复制级的 Reader 摘要；
- Qwen/blocked 是否逐 acquisition 共用同一原始 Reader call。

这些量解释机制，不是主要行为 n，不能用调用数替代 canonical-root 数。

### 5. Delayed 正式行为结果

- 每个 root 一个预注册 Stage4B-qualified cell，以及一次 learned first action 后由
  evaluator-private deterministic exact scorer 得到的
  `1 + real-successor private-oracle shortest remaining length`；
- 明确该 L3 cell 与 diagnostic acquisition endpoint 是同 mapping 下的 controlled transfer，
  不是物理连续 episode；
- 四臂 `post_feedback_penalized_primitive_action_cost` 的 root-level mean；
- primary `reader_output_blocked_blind_jepa_minus_qwen_online_verified_jepa` estimate 与
  root-first stratified paired bootstrap CI；
- `blocked_blind − exact_online` headroom 与 oracle/exact post-feedback 一致性；
- 6 个 JEPA stacks 的 primary 方向、正向数量及 min/median/max；
- primary 所有资格布尔量、唯一 result state 和与其严格对应的 claim boundary。

即使 exact headroom 为零、Reader 大量失败或主效应为负，也必须生成完整 capsule；这是有效
负结果或接口受限结果，不是删行或中止的理由。唯一 result state 必须是：

- `INVALID_EXECUTION_CONTRACT`；
- `INDETERMINATE_NO_STRUCTURAL_HEADROOM`；
- `JEPA_CONTEXT_BRIDGE_FAILED`；
- `VALID_NO_READER_GAIN`；
- `VALID_INCONCLUSIVE`；
- `UNSTABLE_READER_JEPA_BRIDGE`；
- `QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE`。

精确优先级和资格布尔量只以 `config/experiment.json` 为准。

## Capsule 禁止包含

- root、frame、cell、event 或 prompt identity；
- RGB、latent、逐样本/逐 root 数组或 Reader 原始输出；
- checkpoint、cache、日志、用户或服务器绝对路径；
- bootstrap draws、完整 seeds 列表或可重建受限数据的内容；
- 手写的额外性能声明。

允许报告 6 个已登记 stack 的有限 aggregate，因为它用于稳定性判断；不得附逐 root 展开。

## 接收端可作出的声明

若全部资格条件满足，只能声明：在 closed two-rule SwitchDoor 中，从登记 diagnostic
acquisition 得到的反馈后 verified Qwen rule，在同 mapping、独立 fresh L3 counterfactual
cells 上相对 paired blind 改善了冻结 Stage 4B JEPA 的一步动作决策；不声称两处轨迹连续。

否则按 capsule 的唯一 result state 报告是 Reader 限制、JEPA action-interface headroom
不足、stack 不稳定、有效但无收益、有效但不确定，或执行合同无效。Bridge census 阳性本身
不能升级结论。

由于原始数据受限且不会回传，接收端必须写成“服务器内部 scorer 已完成登记检查”，不得写成
“本地独立重放通过”。
