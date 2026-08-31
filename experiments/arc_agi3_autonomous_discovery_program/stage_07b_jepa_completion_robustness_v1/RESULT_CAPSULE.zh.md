# Stage 7B 有限结果 Capsule

服务器数据不可回传。唯一允许转达的是通过 `switchdoor-stage7b validate-capsule` 结构校验的
`switchdoor-stage7b-result-capsule-v1` aggregate JSON。截图、手工表格、日志或部分指标不能替代它。
`validate-capsule` 只验证 schema、digest 和 capsule 内部交叉绑定，不能给外部手工构造的 JSON 授予
正式 producer 身份；normal capsule 必须位于同一次 `formal-evaluate` 原子发布目录中。

## 正常结果

正常 capsule 只能由 `formal-evaluate` 在 execution audit、score 与 private diagnostic 都保持在同一
core 进程内时构造；没有独立正常 `capsule` 命令，也不接受独立 `--provenance` 文件。该命令先生成
formal run receipt，再在同一内存链中投影 capsule。它包含：

- `formal_model_result=true`、唯一 `result_state`、独立 `factor_attribution` 和
  `diagnostic_status`；
- scientific config/freeze、自动派生的 source revision、core source manifest、model roster lock、
  exclusion union、root manifest、
  confirmation roster、first-final claim set、finalization receipt set、claim-ledger snapshot、raw
  trace set、replayed episode set、execution audit、formal score、diagnostic summary、runtime
  materialization 与 formal run receipt 的 digest；
- schema 固定的 bounded `formal_run_receipt`，用于把 source manifest、runtime materialization、audit、
  score、diagnostic digest 与 diagnostic status 交叉绑定；
- 128 roots、768 blocks、五个条件的 expected/observed 行数和 8448 总分母；
- 五个条件的 root-first completion、completed levels、cost、L2/L3 cap、loop、fallback 和计算量；
- primary completion、cost saving、true-vs-wrong、aggregation/horizon/interaction contrast 与 CI；
- 匿名 12 个 single-head cell 的 min/median/max/dispersion 和正方向数量；
- 固定顺序的六个 base x mapping distinct-success-root counts；
- 若诊断完整：true/predicted successor regret、teacher/recursive depth-2 gap、latent drift 和 guard
  over-block aggregate；
- 闭集 incident/deviation 计数与声明边界。

`factor_attribution` 不是互斥标签。只有 primary completion gain 的 estimate 与 CI 下界都为正时，
它才是对象；其中 aggregation main effect、horizon main effect、interaction 各自独立报告一个
`*_positive_supported` 布尔值，严格表示该 contrast 的 estimate 与 multiplicity-adjusted CI 下界
是否同时大于零。primary gain 未确认时该字段固定为 `null`，不能据此声称某因素无效。

`diagnostic_status=INCOMPLETE` 仍可构造正常主实验 capsule，但只能包含登记 reason code，不能声称
瓶颈已经归因。诊断状态不改变 formal result state。

Qualification 不是“CI 看起来为正”即可：固定分母必须完整，primary completion、cost saving 与
true-vs-wrong rule completion 的 estimate 和各自 95% CI lower 都必须严格大于零，且六个
base x mapping cell 各至少两个不同成功 roots。未达到这些条件仍是正常的有效阴性/未确认 capsule，
不能改写为 invalid。

正常原子目录还保留独立的 `core_source_manifest.json` 与 `formal_run_receipt.json`。这两个独立文件不能
回传；capsule 只嵌入登记的 bounded receipt 字段、source manifest digest 与相关 provenance。模型
materialization tensor bundle 在目录发布前已删除。

## Invalid 结果

若 upstream binding、source manifest/current bytes、freshness、model identity、first-final ledger、固定
分母、private firewall、exact replay 或原子正式发布失败，不生成正常目录。`invalid-capsule` 只接受
闭集 reason codes、故障前已确认的 provenance digest 和 incident counts，并固定：

```text
formal_model_result = false
result_state = INVALID_EXECUTION_CONTRACT
factor_attribution = null
diagnostic_status = NOT_INTERPRETABLE
```

模型性能差、提升为零或 CI 跨零不是 invalidity，必须进入正常结果链。

`invalid_report.json` 必须且只能包含 `available_provenance`、`reason_codes`、
`incidents_and_deviations`。允许的 reason codes 只有：`SCIENTIFIC_DEVIATION`、
`UNRESOLVED_VALIDITY_THREAT`、`INCOMPLETE_FIXED_DENOMINATOR`、`RAW_TRACE_REPLAY_FAILURE`、
`MODEL_BINDING_FAILURE`、`FRESHNESS_CONTRACT_FAILURE`、`SERVER_EXECUTION_INTERRUPTED`。确认的 core
source manifest/model lock 不一致可登记为 `MODEL_BINDING_FAILURE`；不确定时使用更保守的
`UNRESOLVED_VALIDITY_THREAT`，不得猜测 provenance。生成后仍必须运行：

```bash
switchdoor-stage7b invalid-capsule \
  --invalid-report /SERVER/STAGE7B/state/invalid_report.json \
  --output /SERVER/STAGE7B/return/result_capsule.json
switchdoor-stage7b validate-capsule --capsule /SERVER/STAGE7B/return/result_capsule.json
```

## 绝对禁止回传

- root、orbit 或 row identity；
- RGB、action、latent、trajectory 或逐 decision/episode/root 结果；
- first-final claims、SQLite ledger、journal events、raw traces、finalization receipts；
- core source manifest、独立 formal run receipt 文件、private diagnostic rows 或 core runner receipt；
- checkpoint tensor、源码/服务器绝对路径、缓存或日志；
- bootstrap draws 或能够恢复 private population/轨迹的自由文本。

回传前必须运行：

```bash
switchdoor-stage7b validate-capsule --capsule /SERVER/STAGE7B/return/result_capsule.json
```

本地测试、smoke、build、服务器 readiness、独立 `validate-*` 通过或未绑定摘要始终不能成为正式模型
结果。只有 `formal-evaluate` 在同一进程完成 audit -> score -> diagnostic -> receipt -> capsule 并原子
发布后，其中的正常 capsule 才可以为 `formal_model_result=true`。
