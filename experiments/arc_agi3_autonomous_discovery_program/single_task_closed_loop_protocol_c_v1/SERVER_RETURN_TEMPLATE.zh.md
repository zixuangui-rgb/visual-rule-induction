# SWITCHDOOR_PROTOCOL_C_SERVER_RETURN

> 本文件不包含任何 Protocol C 结果，而是正式回传的字段合同与异常终止清单。完整评分时，
> `score-c` 从 `protocol_c_score.json`、immutable freeze、execution/confirmation receipts 与已深度
> 验证的 block runtime receipts 自动生成唯一
> `PROTOCOL_C_SERVER_RETURN.zh.md`，不得人工覆盖。若流程在评分前因合同或基础设施问题停止，才按
> 本清单回传 `CONTRACT_INVALID` 或 `INFRASTRUCTURE_INCOMPLETE`；缺失数值写 `N/A`，不能用示例替代。

## 1. 总状态

- 回传合同状态：`<填写：PROTOCOL_C_CONFIRMATION_COMPLETE / CONTRACT_INVALID / INFRASTRUCTURE_INCOMPLETE>`
- scorer 状态：`<填写；完整正式评分必须为 PROTOCOL_C_SCORED>`
- Protocol C config SHA-256：`<填写>`
- `c_binding_id`：`<填写>`
- 源码/runner/scorer 身份：`<填写>`
- confirmation run ID：`<填写>`
- confirmation 是否只消费一次 freeze：`<填写：是/否及证据>`
- output 外 confirmation lease：`<填写路径、SHA-256 与独占创建证据>`
- 是否存在可解释的正式 Protocol C 结果：`<填写：是/否>`

## 2. 上游工件绑定

| 链条 | 实际绑定 | 身份与闭合证据 |
|---|---|---|
| Experiment A freeze→rows/assays→receipt→score | `<填写路径>` | `<填写 freeze/run/checkpoint/hash>` |
| A base/prompt/training manifest/Reader seed 0,1,2 | `<填写路径>` | `<填写 identity/tree hashes>` |
| Experiment B manifest→840 raw rows | `<填写路径>` | `<填写 manifest/raw hash>` |
| B conditioned predictor seed 0,1,2 | `<填写路径>` | `<填写 checkpoint/semantic-space identity>` |
| C0 四件原始工件 | `<填写路径>` | `<填写共同 c0_binding_id、GO 状态与 hashes>` |
| Protocol C roots/freeze/schedule | `<填写路径>` | `<填写 c_binding_id 与 hashes>` |

若以上任一链条不能唯一闭合，状态必须是 `CONTRACT_INVALID`；截图或 checkout 中的说明文档不能
替代正式原始工件。

## 3. 数据、配对与固定分母

| 项目 | 注册值 | 实际值 | 状态/证据 |
|---|---:|---:|---|
| fresh canonical roots | 64 | `<填写>` | `<填写>` |
| 与 A/C0 canonical root + D4 orbit overlap | 0 | `<填写>` | `<填写>` |
| shared L1 acquisition receipts | 384 | `<填写>` | `<填写>` |
| Full Carry trajectories | 384 | `<填写>` | `<填写>` |
| Level Reset trajectories | 384 | `<填写>` | `<填写>` |
| downstream trajectory rows | 768 | `<填写>` | `<填写>` |
| L2/L3 level rows | 1536 | `<填写>` | `<填写>` |
| 独立统计 roots `n` | 64 | `<填写>` | `<填写>` |

分母闭合：`<填写：所有注册行如何等于 complete + retained model failures；基础设施缺失另列，不用占位性能行>`

## 4. 有效性检查

| 检查 | 状态 | 证据路径/摘要 |
|---|---|---|
| fresh candidate stream、root IDs、D4 balance 与 model-free qualification | `<填写 PASS/FAIL>` | `<填写>` |
| same/cross twins 在首个真实规则效果前一致 | `<填写>` | `<填写>` |
| Reader seed `s` 只配 conditioned predictor seed `s` | `<填写>` | `<填写>` |
| 两臂共享同一 acquisition/Reader output/L2 起点 | `<填写>` | `<填写>` |
| Reader 只在 informative L1 red INTERACT 后调用一次，L2/L3 为 0 | `<填写>` | `<填写>` |
| Full Carry known branch 实际由 conditioned predictor 生成 `INTERACT` successor | `<填写>` | `<填写>` |
| Level Reset UNKNOWN predictor request 恒为 0 | `<填写>` | `<填写>` |
| public/private/oracle/future 输入防火墙 | `<填写>` | `<填写>` |
| prediction 未写入 factual ledger/RuleBelief | `<填写>` | `<填写>` |
| 两臂 checkpoint、预算、action order、planner、fallback、scorer 匹配 | `<填写>` | `<填写>` |
| 模型 frozen/eval、optimizer steps=0、checkpoint 前后身份不变 | `<填写>` | `<填写>` |
| 固定行唯一、失败保留、无选择性重跑或 confirmation 调参 | `<填写>` | `<填写>` |
| row→root/mapping/seed/arm/acquisition/checkpoint/trace 可追溯 | `<填写>` | `<填写>` |

任一科学有效性检查失败时，总状态标为 `CONTRACT_INVALID`；性能值只能列为不可解释观测。

## 5. 正式主结果

| Arm | root-level L2/L3 penalized cost | root-first 95% CI | L2/L3 completion | UNKNOWN fallback | predictor-no-plan fallback |
|---|---:|---:|---:|---:|---:|
| Full Carry | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` |
| Level Reset | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `N/A（不得调用 predictor）` |

- scorer contrast：`<填写；必须为 level_reset_minus_full_carry>`
- `primary.mean_paired_difference`：`<填写>`
- `primary.ci95`：`<填写 [lower, upper]>`
- `primary.independent_roots_n`：`<填写；必须为 64>`
- `primary.bootstrap_draws` / `primary.bootstrap_seed`：`<填写>`
- `predictor_request_coverage`：`<填写：逐 mapping × seed 的 registered/with-request/covered>`
- `decision.ci_lower_bound_greater_than_zero`：`<填写 true/false>`
- `decision.each_mapping_seed_has_full_carry_predictor_request`：`<填写 true/false>`
- `decision.primary_support_rule_satisfied`：`<填写 true/false>`
- `decision.interpretation`：`<填写>`
- `decision.performance_is_not_a_validity_or_run_stopping_gate`：`<填写；必须为 true>`

`NOT_SUPPORTED` 是正式零/负/不确定结果，不是协议无效，也不能触发追加 arm、换 root 或只重跑低分
block。

## 6. 预注册诊断

| 诊断 | 固定分母 | 结果/计数 | 说明 |
|---|---:|---:|---|
| three-level completion | `<填写>` | `<填写>` | `<填写 root-first summary>` |
| L2/L3 completion | 1536 levels | `<填写>` | `<填写>` |
| first-effective-switch alignment | 1536 L2/L3 levels | `<填写>` | `<填写；未到达/无有效开关按 scorer 的 false 保留>` |
| Reader outcomes | 384 acquisitions | `<填写 accepted/unknown/rejected/format_error/timeout>` | `<填写>` |
| Full Carry predictor requests | 384 trajectories | `<填写 request/trajectory counts>` | `<填写>` |
| encountered predictor effect exact | `<填写 encountered calls>` | `<填写>` | `诊断，不是新的 finite-table generalization` |
| predictor-no-plan fallback | `<填写>` | `<填写>` | `<填写>` |
| UNKNOWN fallback | `<填写>` | `<填写>` | `<填写>` |
| NO_ACTION / action-cap / episode failure | `<填写>` | `<填写>` | `<填写>` |

## 7. 环境适配、incidents 与恢复

- 硬件/软件环境：`<填写>`
- 模型加载、dtype、并行、缓存和路径：`<填写>`
- engineering adaptations：`<填写；无则 NONE>`
- protocol deviations：`<填写；无则 NONE>`
- infrastructure incidents：`<填写；无则 NONE>`
- 同一 `c_binding_id` 原样恢复的 blocks：`<填写；无则 NONE>`
- unresolved invocation intents：`<填写；无则 NONE，存在时不得自动重试>`
- 未解决风险：`<填写；无则 NONE>`

环境差异本身不构成科学无效；说明它是否改变模型输入、权重、配对、预算、分母或评分。

## 8. 结果解释

### 观察到什么

`<填写：只陈述正式数值、方向与模型失败计数>`

### 支持什么

`<填写：严格按 config 的 primary_support_rule 与 claim_boundary>`

### 不支持什么

`<填写：至少覆盖 unseen Reader prompt、unseen predictor semantics、联合训练、JEPA 必要性、开放机制发现、ARC-AGI-3 与一般世界模型外推>`

## 9. 正式工件登记

| 工件 | 绝对路径 | 行数/大小 | SHA-256/身份 |
|---|---|---:|---|
| Protocol C root manifest | `<填写>` | `<填写>` | `<填写>` |
| immutable freeze | `<填写>` | `<填写>` | `<填写>` |
| external confirmation lease | `<填写>` | `<填写>` | `<填写>` |
| external phase journal | `<填写 .phases/>` | `<填写：1152>` | `<填写 tree SHA-256>` |
| one-shot consumption receipt | `<填写>` | `<填写>` | `<填写>` |
| execution receipt | `<填写>` | `<填写>` | `<填写>` |
| acquisition JSONL | `<填写>` | `<填写：384>` | `<填写>` |
| trajectory JSONL | `<填写>` | `<填写：768>` | `<填写>` |
| per-block receipts | `<填写 blocks/>` | `<填写：384>` | `<填写>` |
| atomic acquisition/arm stages | `<填写 staging/>` | `<填写：384 + 768>` | `<填写>` |
| score JSON | `<填写>` | `<填写>` | `<填写>` |
| confirmation receipt | `<填写>` | `<填写>` | `<填写>` |
| runner/scorer source | `<填写>` | `<填写>` | `<填写>` |
| logs/incident ledger | `<填写>` | `<填写>` | `<填写 tree SHA-256；无 incident 则 null>` |

不要只回传截图；上述机器工件必须保留并可重放。
