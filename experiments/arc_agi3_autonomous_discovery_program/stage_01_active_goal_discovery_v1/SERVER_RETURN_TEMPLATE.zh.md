# Stage 1A 服务器唯一结果回传

> 文件名固定为 `STAGE_01_SERVER_RETURN.zh.md`。
>
> 本文档足以支持当前阶段的资格与下一步决策，但不能替代服务器原始工件的独立重评分。
>
> 所有未知值写成 `null (reason: ...)`；不能留空、写 `TBD` 或猜测。

## 1. 身份与一句话结论

| 字段 | 值 |
|---|---|
| experiment_id | null (reason: 未填入) |
| protocol_version | null (reason: 未填入) |
| source_status | null (reason: 未填入) |
| final_run_state | null (reason: 未填入) |
| git_commit | null (reason: 未填入) |
| config_sha256 | null (reason: 未填入) |
| protocol_sha256 | null (reason: 未填入) |
| scientific_implementation_sha256 | null (reason: 未填入) |
| run_id / generated_at_utc | null (reason: 未填入) |
| new_model_calls / new_training_runs | null (reason: 未填入) |
| Python / PyTorch / CUDA / device | null (reason: 未填入) |

**一句话结论：** null (reason: 未填入；不得由 renderer 猜测)

## 2. Selection 与实现冻结

两个面板各自保留 selection 的完整 pooled baseline 选择、固定 tie order、科学实现 digest、
时间和输入 row receipts；两个 confirmation banks 都必须晚于两个 selection 时间中的较晚者。
Git commit 比较显式展示，但实现是否冻结以 scientific implementation digest 为准。

| panel | independent_root_dyads | metric | winner | candidate_scores | tie_order | selected_at_utc | package_git_commit | confirmation_git_commit | git_commit_status | scientific_implementation_sha256 | selection_row_files | confirmation_generated_at_utc | freshness_status |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|
| null | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | UNKNOWN |

## 3. 有效性检查

每项必须为 `PASS`、`FAIL` 或 `UNKNOWN`，并绑定证据。

| check_id | expected | observed | status | evidence | consequence |
|---|---|---|---|---|---|
| null | null (reason: 未填入) | null (reason: 未填入) | UNKNOWN | null (reason: 未填入) | 不允许作有效性结论 |

## 4. 分母闭合

`core_uniform` 与 `prior_conditioned_goal_ordering` 的全部注册 arm 必须逐行出现；数值失败进入固定分母，基础设施 invalid 单列。

| panel | arm | expected_roots | observed_roots | expected_episodes | scored | success | timeout | numeric_failure | infrastructure_invalid | missing | duplicate | fixed_denominator_included |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| null | null | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) |

## 5. 两个面板的完整 arm 结果

### core_uniform

### prior_conditioned_goal_ordering

两个面板都使用下表，并完整列出七个 Stage 1A arms 与相应 causal controls；prior-conditioned 面板还必须包含 `prior_blind`。

| arm | independent_roots | episodes | l1_completion | l2_completion | joint_completion | primary_efficiency | primary_efficiency_ci | mean_real_actions | capped_action_cost | excess_actions | actions_to_decisive_feedback | l1_capped_action_cost | l1_cost_efficiency | l2_cost_efficiency | directional_correctness | teacher_intent_agreement | prior_flip_teacher_agreement | repeat_state | noop | invalid | reset |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| null | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) |

## 6. 主对比与资格

### 主对比

| panel | contrast_id | estimand | estimate | ci | root_level_sd | threshold_or_margin | multiplicity | decision | claim |
|---|---|---|---:|---|---:|---|---|---|---|
| null | null | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | UNKNOWN | null (reason: 未填入) |

### 资格矩阵

| gate_id | threshold | estimate | ci_or_bound | status | implication |
|---|---|---:|---|---|---|
| null | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | UNKNOWN | 不允许作资格结论 |

必须分别给出 `overall_status`、`core_uniform` 与 `prior_conditioned_goal_ordering` 的资格状态，不能把两个面板合并。

## 7. Controls 与 headroom

### Controls

| panel | control | expected_signature | observed | status | interpretation_limit |
|---|---|---|---|---|---|
| null | null | null (reason: 未填入) | null (reason: 未填入) | UNKNOWN | 不允许作机制结论 |

### Headroom

| panel | teacher_minus_nearest | teacher_minus_progress | decision_disagreement_fraction | task_classification | gap_quantiles | evidence |
|---|---|---|---|---|---|---|
| null | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) |

## 8. 工程适配、协议偏差与 incident/retry

分别列出 `engineering_adaptations`、`protocol_deviations` 和 `incidents`。确实没有时提供一条显式 `NONE` 记录，不能省略整节。

## 9. Artifact receipts

| logical_role | present | source_status | server_relative_path | byte_size | sha256 | producer | note |
|---|---|---|---|---:|---|---|---|
| null | false | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | null (reason: 未填入) | 无法进行工件绑定 |

路径使用相对实验根目录的形式；不要写凭证或未脱敏服务器前缀。

## 10. Claim boundary 与 next step

### 本实验支持

- null (reason: 未填入)

### 本实验不支持

- null (reason: 未填入)

### 证据边界

null (reason: 未填入；必须说明单 Markdown 不能替代 raw artifacts 独立重评分)

### 下一步

null (reason: 未填入；必须由 final state 和注册决策矩阵导出)

## 11. 机器可读 JSON

正文最后必须嵌入 renderer 生成的真实 JSON；正文和 JSON 数值必须一致。最小 schema 为：

```json
{
  "schema_version": "stage01-server-return-v1",
  "identity": {},
  "one_sentence_conclusion": {"value": null, "reason": "未填入"},
  "selection_and_freeze": [],
  "validity_checks": [],
  "denominator_closure": [],
  "panels": {"core_uniform": {}, "prior_conditioned_goal_ordering": {}},
  "primary_contrast": [],
  "qualification": {},
  "controls": [],
  "headroom": {},
  "engineering_adaptations": [],
  "protocol_deviations": [],
  "incidents": [],
  "artifact_receipts": [],
  "claim_boundary": {
    "supported": [],
    "not_supported": [],
    "evidence_boundary": {"value": null, "reason": "未填入"}
  },
  "next_step": {"value": null, "reason": "未填入"}
}
```
