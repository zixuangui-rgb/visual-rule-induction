# Stage 1B-replay 服务器唯一结果回传合同

正式回传文件固定为 `STAGE_01B_REPLAY_SERVER_RETURN.zh.md`。它必须由本包
`switchdoor_stage1b_replay.report` renderer 从 canonical score payload、runtime metadata 与
artifact receipts 生成，不手工拼接正文。Markdown 正文和末尾 JSON 必须来自同一个 canonical
对象；缺失值写成 `null (reason: ...)`，机器对象写成
`{"value": null, "reason": "..."}`。

若 runtime 的 `protocol_deviations` 存在任一非 `NONE` 记录，renderer 必须保留直接观测数值，
但把最终状态强制改为 `CONTRACT_INVALID`，清空本次运行的 supported claims，并禁止进入
Stage 1B-live。工程适配与 incident 不自动等同于协议偏差，三者必须分开记录。

## 1. 身份与一句话结论

必填：renderer schema、注册/观测 protocol identity、run ID、源码/config/protocol/科学实现与
freeze receipt 身份、生成时间、`final_run_state`、`overall_status`、一句话结论。

## 2. 上游绑定

逐项报告 Stage 1A confirmation source、V3.3 五 seed reader bundle、冻结 V-JEPA2 encoder 的
expected identity、observed identity、状态与证据。

## 3. Reader freeze 与 confirmation freshness

报告 freeze receipt、冻结时间、confirmation 生成/打开时间、selection 与 confirmation
identities、科学实现 digest、freeze 后 mutation、freshness 判定，以及五个 seed 的 upstream、
adapted、scratch checkpoint 绑定。

## 4. 有效性检查

逐项报告 orbit/split 隔离、固定分母 exact-once、prefix 配对、forbidden-field exposure、
no-writeback、T7/downstream freeze、exact replay、freeze-before-confirmation、finite/root-first 与
protocol-deviation-free。每行必须有 expected、observed、status、evidence、consequence。

## 5. 固定分母闭合

两个 panel × 全部 13 arms 逐行报告 expected/observed roots、expected/observed/scored rows、
success、timeout、numeric failure、infrastructure invalid、missing、duplicate、固定分母纳入状态
与 receipt。失败与 timeout 不得从分母删除。

## 6. 两个 panel 的完整 arms

分别报告 `core_uniform` 与 `prior_conditioned_goal_ordering`，不得合并 panel。每个 panel
必须包含全部注册 arms 的 L2 completion、cap-normalized efficiency、CI、首 intent agreement、
NLL、Brier、accuracy、ECE、overconfident-wrong、cost/failure counts；另列 belief/calibration
metrics 与 factor-cell heterogeneity。

## 7. Training 与 calibration

把注册 recipe 与 observed ledger 分开：train/selection roots、family、seed、初始化、final
epoch、loss、checkpoint/sha256、失败；以及 adapted/scratch/zero-shot 每 seed 的 temperature、
selection NLL、grid/freeze status。不得按 confirmation 选择 seed、epoch、checkpoint 或温度。

## 8. T7 正控、exact replay 与 belief headroom

两个 panel 分开报告 fresh-WIN T7、structured-history oracle、exact replay、exact-vs-reset、
exact-vs-flipped、reader 首 intent agreement 与 reader-vs-reset。每行包含 estimate、95% CI/界、
注册 threshold、status、evidence 与 interpretation。

## 9. P2、post-feedback tail 与 opposite-history 因果支撑

两个 panel 分开报告 P2 causal cut、tail-masked agreement、opposite-history route flip；不能用
P3 表面性能替代这些因果支撑门。

## 10. 主对比、95% CI 与 LOSO

每个 panel 报告 paired root estimand、point estimate、95% CI 上下界、root SD、独立 roots、
bootstrap unit/次数/seed、point 与 CI threshold/decision。另报告五个 leave-one-reader-seed-out
结果；seeds 不是独立样本。

## 11. 资格门与最终状态

报告完整 gate matrix、两个 panel 状态、最终状态、理由与 decision trace。最终状态只允许
协议注册的八种状态，并按注册优先级解释；性能差不得删减剩余 arms。

## 12. Runtime 与三类 ledger

报告运行环境/命令/设备/时间，以及彼此独立的 engineering adaptations、protocol deviations、
incident/retry ledger。若无事项，必须写显式 `NONE` 记录；空数组不等于 `NONE`。

## 13. Artifact receipts

为服务器保留的 roots、prefix banks、frames、T7 logits SQLite、training logs、checkpoints、
freeze receipt、branch traces、完整 confirmation rows、root aggregates、bootstrap payload、
runtime metadata、canonical score payload 与 receipt manifest 报告 server-relative path、bytes、
SHA-256、producer、verification status。该表证明留存/身份，不冒充 raw artifacts 已回传。

## 14. Claim boundary 与 next step

分别写最高允许 claim、本次运行实际 supported claims、明确 unsupported claims、证据边界与
下一步。仅 `QUALIFIED_STAGE1B_REPLAY` 可授权另建并冻结
`stage_01b_history_reader_live_v1`；不得用 confirmation 再调 reader。

## 15. 同源机器可读 JSON

末尾嵌入 renderer 使用的完整 canonical JSON，排序键、有限数值、UTF-8。正文表格不得另有
一套计算或手工更改的状态/claim。
