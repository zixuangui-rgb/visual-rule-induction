# Stage 1B-replay v2 服务器唯一回传合同

正式回传文件固定为 `STAGE_01B_REPLAY_V2_SERVER_RETURN.zh.md`。它必须由
`switchdoor_stage1b_prior_override.report` 从 canonical score、runtime metadata 与 artifact
receipts 确定性生成，不允许手工拼接正文或另写一份 summary。

正文与末尾 JSON 必须来自同一个 canonical object。缺失或未运行的值必须用结构化
`{value: null, reason: ...}` 或等价明确对象表示，不能写猜测数字、NaN/Infinity 或把缺失行从
分母静默移除。

若 runtime ledger 存在任一非 `NONE` protocol deviation，renderer 必须保留直接观测结果，
但把 final state 置为 `CONTRACT_INVALID`、清空 supported claims，并禁止 Stage 1B-live。
engineering adaptation 与 incident 不自动等同 protocol deviation，三类 ledger 必须分开。

## 1. 身份与 v1 继承

报告 renderer schema、protocol/run/source/config/protocol/scientific-implementation identity、
生成时间和最终状态。lineage 必须逐项给出 expected、observed、status 与 evidence：

- v1 freeze receipt；
- 五个 adapted checkpoint 与五个 frozen temperatures；
- V3.3/T7 与 V-JEPA identity；
- v2 adoption receipt；
- v1 server-return 文件与 embedded canonical JSON 的 core evidence anchor。

parent core anchor 必须明确为 `VERIFIED` 或 `UNVERIFIED`，不能用 reader artifact lineage 代替
历史 core result。路径迁移应记录实际路径和内容核验，不因路径不同自动失败。
若报告授权 live，lineage 还必须表明最终 scorer 已重新读取并登记原 v1
server-return，独立复核其 core，且与 adoption anchor 完全一致。

## 2. Model-free assay 与 dry-run

分别报告：

- preflight split identity、完整 root/cell 分母、learned-model call count；
- preflight 注册的 aggregate headroom、intent 与 L1 history-semantics metrics；
- 每项 95% CI、threshold、PASS/FAIL 和证据；
- dry-run 的 `NON_EVIDENTIARY` 标记、completion receipt，以及实际吞吐/资源与工程问题；若
  runtime ledger 未记录某项，使用 `{value: null, reason: ...}`，不能猜数；
- confirmation 一次暴露 identity；
- 正式 confirmation model-free assay 的同类 headroom/intent metrics；
- assay 前 `pre_history_frame_ids`、count、set SHA-256，以及“无 assay 前 confirmation RGB 可复用”的
  审计结果；
- 原始 model-free assay branch rows 的 path/SHA-256，并证明 certificate metrics/gates 已从这些
  原始行重算；同时登记由冻结 Stage 1A 精确重放原始行的 source-reconstruction audit；
- 若在 learned inference 前合法停止，明确停止点和未产生工件的原因。

preflight、dry-run 和 confirmation 必须分开，不得把 preflight/dry-run roots 或指标并入正式
reader bootstrap。报告应证明 aggregate assay 没有被用于 per-root 过滤、删除或补样。

## 3. 有效性与固定分母

逐项报告 orbit/split 隔离、fixed-generator all-inclusion、四格完整性、九-arm exact-once、
model-visible firewall、target-twin pre-feedback identity、no-writeback、frozen state、exact replay、structured oracle、blocked/reset
rowwise identity、confirmation write-once、finite/fixed-failure-cost、root-first scoring 与
protocol-deviation-free。

固定分母按 split、condition view 和 arm 给 expected/observed roots、histories、rows、success、
timeout、numeric/infrastructure invalid、missing、duplicate 与是否保留失败。若 assay 合法地在
model inference 前停止，未运行 rows 不得伪装成模型失败。

冻结 reader 在合法输入上的 `MODEL_OUTPUT_FAILURE` 必须保留 raw output，并按注册 failure cost
与 intent mismatch 进入分母；不得把这类行写成 infrastructure invalid 后删除。loader、
checkpoint、scorer 或全局 numeric implementation 故障须与单行模型失败分开。

## 4. 三个共享-root analysis views

分别报告：

- conflict equal-weight；
- consistent equal-weight；
- natural-prior weighted secondary。

每个 view 登记条件权重、独立 root 数、主 paired contrast、point、95% CI、root SD、bootstrap
unit/strata/replicates/seed 与解释边界。必须明确三者共享同一 confirmation roots，不是三个 panel
或三份独立样本。directional override 只在事前固定 exact/reset-disagreement 子分母报告，不作
资格门；natural-prior view 也不作资格门。

## 5. 九个 replay arms

每个注册 arm 报告 expected/observed rows、completion、cap-normalized efficiency、CI、capped
cost、first-intent 与 exact agreement、success/unsuccessful、timeout、`MODEL_OUTPUT_FAILURE`、完整
failure-code counts、missing/duplicate/numeric-or-infrastructure-invalid 和 status。arms 名称与语义
必须直接来自机器配置，不得只展示有利子集。完整正式报告中的 infrastructure invalid 必须为零；
否则实验是不完整或合同无效，而不是从分母删除后继续评分。

`reader_computed_but_blocked` 另报告 computed reader belief 以及与 level-reset 的 rowwise planner
input/trace/result identity。

## 6. Belief、因果与 shortcut 诊断

报告 reader main 与必要 controls 的 NLL、Brier、accuracy、ECE、overconfident-wrong；并报告
fresh-WIN T7、P2 causal cut、tail mask、opposite history、key-event direction mask、exact-flipped、
五个 LOSO 与 36-cell heterogeneity。

fresh-WIN T7 gate 固定使用 `conflict_equal`。只有 control 自身成功返回，或失败 provenance 明确
指向 `last_factual_win_t7`，才能把 gate FAIL 归因 upstream T7；其他 reader prediction failure
造成的 history-level 连带惩罚必须标为 `NOT_EVALUABLE_OTHER_READER_FAILURE`，不能冒充 T7 不足。

`SINGLE_FRAME_SUFFICIENT_ON_V2` 与 `DIRECTION_MASKED_SUFFICIENT_ON_V2` 必须作为两个独立、
不改变 final state 的 limitation flags 报告，不能静默吸收到正向结论。前者约束 HistoryGRU、
adaptation 和长历史必要性表述，后者约束 T7 color-direction evidence 必要性表述。

五个 LOSO 只作正交 robustness diagnostic。任一 point 低于 -0.02 时报告
`LOSO_FRAGILITY_ON_V2`、对应 seed、point、CI 和 consequence；它不是资格门，不能单独产生
`VALID_NEGATIVE_FROZEN_READER` 或阻止 live 授权。

## 7. 资格门与最终状态

列出完整 gate matrix，每行包含 gate/family/view、estimate、95% CI、注册 threshold、status、
evidence 和 implication。status 除 PASS/FAIL 外允许注册的
`NOT_EVALUABLE_OTHER_READER_FAILURE`。final state 必须按 `config/experiment.json` 的注册优先级
自动选择，并附 decision trace，不能由 operator 自由改写。

main 三分法必须明确登记 failed gate IDs 和 clearly-negative gate IDs：只有失败 main gate 的
CI upper 严格低于该 gate `point_min` 才是 `VALID_NEGATIVE_FROZEN_READER`；其余跨阈值失败是
`VALID_INCONCLUSIVE`。LOSO 不进入该判定。

若 v2 全部门通过但 parent core anchor 无法机器验证，必须使用注册的
`VALID_PRIOR_OVERRIDE_ONLY_PARENT_CORE_UNVERIFIED`，保留 v2 窄 claim，但不得授权 live。

## 8. Runtime ledger

报告实际环境、device、batch/shards、wall time、峰值资源、命令与开始/结束时间，以及彼此独立
的 engineering adaptations、protocol deviations 和 incidents。确实没有事项时，每类保留一条
显式 `NONE`；空数组不等于已说明没有事项。不得写入 token、cookie、password、secret 或代理
凭据。
无 protocol deviation 时只接受单条规范记录
`{"deviation_id":"NONE","description":"No protocol deviation recorded."}`。其他 `NONE`
变体、额外字段、多条 sentinel 或实质偏差描述均按真实 deviation 处理。

## 9. Artifact receipts

对执行器实际产生并由 CLI 验证的服务器工件，逐项报告 logical role、server path、bytes、SHA-256、
producer、verification status 与必要备注。至少包括 adoption、preflight certificate、runtime ledger，
以及抵达相应阶段后的 dry-run completion、confirmation exposure/root/assay、history/data audit、
T7 SQLite、belief cache 和 replay shards/receipts。若最终状态依赖已验证 parent core，还须登记
最终 scorer 实际重读的 v1 server-return receipt。

当前 Markdown 中的 `artifact_receipts` 数组本身就是 receipt index，不再要求第二份重复 index。
root aggregates、bootstrap summaries 与 canonical score 已完整嵌入末尾同源 JSON，不另造重复
server 文件或 hash manifest；若执行器确实额外保存，可登记，但不作为科学硬门。

receipt 证明身份和留存，不冒充原始工件已随 Markdown 回传。

## 10. Claim boundary 与下一步

分别报告：

- 配置允许的最高 v2-only claim；
- 本次运行实际 supported claims；
- 明确 unsupported claims；
- parent core 是否足以合并；
- evidence boundary；
- authorized next step。

只有 `QUALIFIED_STAGE1B_REPLAY_V2` 可以写入另建 Stage 1B-live 协议。其他状态均不得把 live
描述成已经授权或已经通过。

## 11. 同源机器可读 JSON

末尾嵌入 renderer 使用的完整 canonical JSON，UTF-8、有限数值、稳定键顺序。正文表格不得有
另一套手工计算的指标、状态或 claim。服务器应在回传前重新解析该 JSON，并验证其中 final
state、supported claims 与正文一致。
