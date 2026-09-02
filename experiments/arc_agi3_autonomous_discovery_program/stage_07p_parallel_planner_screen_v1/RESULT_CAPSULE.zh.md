# Stage 7P aggregate-only Result Capsule

服务器 raw 数据不得回传。唯一标准转达产物是：由完整 S2 raw traces 精确重放得到服务器私有
`score.json`，再由该 score 投影并与同一 score 交叉验证的
`switchdoor-stage7p-aggregate-result-capsule-v1` JSON。

`score.json` 保存 96 个 root 的四个注册 contrast 输入，以便在服务器上独立复算配对 bootstrap；
这些逐 root 输入不得进入 capsule，也不得回传。

截图、日志、手工表格、selection 指标、本地测试或 smoke 都不能替代 capsule。

## 1. 构造与验证

服务器先准备一个只含聚合运行信息的 `compute_ledger.json`。它必须且只能包含以下字段：

```json
{
  "hardware_summary": "aggregate hardware description",
  "software_summary": "aggregate software/runtime description",
  "wall_time_seconds_by_phase": {
    "offline_screen": 0.0,
    "live_selection": 0.0,
    "confirmation": 0.0
  },
  "gpu_hours_total": 0.0,
  "infrastructure_retry_count": 0,
  "runtime_adaptations": []
}
```

时间和 GPU-hours 必须是非负有限数，retry 必须是非负整数；两个摘要及每条 adaptation 必须是非空、
不超过 256 字符的聚合文本，adaptations 最多 32 条。不得在这些字段中编码 private identity 或轨迹。
然后运行：

```bash
switchdoor-stage7p build-capsule \
  --score OUT/score.json \
  --compute-ledger OUT/compute_ledger.json \
  --output OUT/result_capsule.json

switchdoor-stage7p validate \
  --kind capsule \
  --path OUT/result_capsule.json \
  --score OUT/score.json
```

`--score` 验证很重要：它要求 capsule 是该 formal score 的精确投影，而不只是一个自哈希 JSON。
所有 `--output` 都是 create-once，已有文件不会被覆盖。

## 2. Capsule 包含什么

正常 capsule 固定包含：

- scientific config、frozen model、confirmation roots/roster、selection lock、raw-trace set 和 score 的
  provenance hashes；
- 固定分母：96 independent roots、2 mappings、3 base families、每 block 3 methods，以及
  1,728 expected/observed episode rows；
- `selected_challenger_id`；
- 三方法 × 两 mappings × 三 bases 的 18 个 aggregate cells，字段为 completion、penalized cost、cap
  rate、predictor nodes 和 model-output failures；
- 四个登记 contrasts 及 95% CI：selected-H3 completion 主对比、selected-legacy completion 次对比、
  H3-legacy 描述对比、H3-selected cost 对比；
- 固定 inference scope、且仅含三个登记聚合计数的 incident counts、aggregate compute ledger 和 result state；
- capsule 自身 SHA-256。

这些是跨 96 roots 的 root-first 聚合，不含逐 root 数据。`compute_ledger` 只记录上节固定字段；它不是
新的科学结果，也不得包含可恢复 private population、row identity 或 trajectory 的内容。

## 3. 结果状态

- `CONFIRMED_SELECTED_PLANNER_COMPLETION_GAIN`：selected-H3 completion estimate > 0、95% CI lower > 0，
  且 H3-selected cost-saving estimate ≥ 0；
- `VALID_COMPLETION_GAIN_COST_UNCONFIRMED`：completion gain 被确认，但 cost 条件未满足；
- `VALID_COST_POINT_ESTIMATE_ONLY`：completion gain 未确认，但 cost-saving 点估计 > 0；
- `VALID_NO_CONFIRMED_PLANNER_GAIN`：没有被确认的 planner completion gain，也没有上述 cost-only 状态；
- `INVALID_EXECUTION_CONTRACT`：科学合同无效；当前正常 `score-confirmation -> build-capsule` 路径不会把
  这种执行伪装成正式模型结果。

低分、负点估计、CI 跨零、fallback 多或 winner 不优于 legacy 都是有效结果，必须保留，不能写成
invalid 或据此省略 S2。

## 4. 绝对禁止回传

- raw/canonical roots、orbit、snapshot、row 或 block identity；
- RGB、latent、action、S0 shared-node receipt/registry、node-value、trajectory、raw trace 或 replayed
  per-episode outcome；
- per-root/per-row/per-decision 数据、bootstrap draws；
- model checkpoint、tensor、源码、服务器绝对路径、cache 或日志；
- selection/confirmation private manifests、rosters、完整 score 或 incident detail；
- 任何把上述数据换名后嵌入 `compute_ledger` 或自由文本的做法。

服务器应保留全部 private artifacts，只转达通过上述 score-bound validation 的
`result_capsule.json`。若出现科学偏差、split/身份/replay/分母错误或未解决的 infrastructure interruption，
停止正常 score/capsule 链；当前包没有可手工填写的 invalid capsule 命令，不得自行伪造一个 normal
capsule。
