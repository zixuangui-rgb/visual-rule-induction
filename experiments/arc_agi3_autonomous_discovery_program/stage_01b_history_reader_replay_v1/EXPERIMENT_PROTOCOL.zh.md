# Stage 1B-replay 实验协议：冻结历史上的 belief reader 替代

状态：**事前注册；尚无本实验结果。**

本文件是唯一人类可读科学协议，`config/experiment.json` 是唯一机器可读科学事实源。
所有数值、枚举、seed、规模、阈值和聚合规则以配置为准；结果生成后不得改名、换门、
补 root 或另选 seed。

## 1. 唯一问题

> 在 fresh roots 上，先由冻结的 Stage 1A `active_goal_main` 生成并永久冻结公共 L1
> 历史；随后只把 fresh L2 起点的 exact carried belief 换成 train/selection roots 上适配、
> confirmation 前冻结的 T7+HistoryGRU 输出。冻结其余 known-dynamics 闭环后，reader
> 能否保持相对 exact belief 的低代价，并排除仅解码 exact explorer 后续行为的捷径？

这不是 live 实验。Reader 不参与历史采集，也不读取 replay branch 新产生的事件。

## 2. 唯一变量与冻结项

唯一正式变量是同一 L2 snapshot 注入 planner 的 belief source。冻结项包括：

- Stage 1A 布局语义、active collection policy、public state 和 factual event semantics；
- 每个 root/prior/target 的完整 L1 prefix 与 L2 初始 snapshot；
- 两个 candidate intents、active objective、tie-break、exact router 和 root action cap；
- 一真实动作一重规划；
- L2 的真实 goal-entry updater、失败计分和 scorer；
- T7、V-JEPA、五个 seed、训练 recipe、末 epoch、calibration 和聚合顺序。

Reader 在 L2 第一次 planner 调用前只运行一次。若 L2 后来真实进入目标，仍由原 Stage 1A
factual updater 更新当前 belief；不得把 reader belief 永久锁死，也不得再次调用 reader。

## 3. 输入、输出与因果时间边界

Reader 每个真实 L1 successor 只收到：冻结 T7 的 `[green_logit, blue_logit]`、真实 action、
事实 `CONTINUE/WIN`、顺序和有效长度。严格排除配置列出的 private、identity、geometry、
future 和 scorer 字段。RGB frame ID 是 PNG 内容 hash，不含 target-coded 路径或文件名。

两个注册 prefix：

- `P2 causal cut`：第一次真实 goal-entry 的事实事件已经写入，但更新后的 exact belief 尚未
  影响任何下一动作；它检验 reader 是否能从因果过去恢复 belief；
- `P3 L2 start full`：完整 L1 已结束、fresh L2 尚未第一次规划；它是闭环主输入。

P3 含有 exact explorer 在第一次反馈后的动作后代，可能泄漏 teacher policy。因此 P2、
post-feedback tail mask 与 opposite-history intervention 是资格支持门，不是可选可视化。
若只有 P3 full 通过，不能资格化。

## 4. 数据与独立单位

一个 `root_id` 就是一个独立 two-level dyad；L1/L2、target twins、prior variants、P2/P3、
五 reader seeds、arms 和所有动作均是 root 内重复，不扩大 n。

每个 panel/split 在 Stage 1A 的 36 个结构 cell 内精确平衡。完整 root 与全部 D4 orbit 只能
属于一个 split。Stage 1B 所有 root banks 还必须排除已审核 Stage 1A banks 的 D4 orbits。

Train 只适配 HistoryGRU；selection 只冻结 temperature 与 receipts，不选 seed/epoch；
confirmation 在全局 reader freeze 后 fresh 生成并一次性打开。任何历史上查看过的 Stage 1A
或 V3.x confirmation row 都不能成为本轮 confirmation。

两个 panel 使用独立 banks、分别统计：

- `core_uniform` 是正式 primary replay qualification；
- `prior_conditioned_goal_ordering` 只检验 reader 对另一种 frozen collection-policy history
  分布的 post-feedback transfer，不声称替换 pre-feedback 非均匀 prior。

最终完整资格要求两个 panel 都通过，但不得把它们扁平合并扩大样本量。

## 5. RGB 与上游 reader

Stage 1A 物理保持纯符号。唯一新 adapter 是把 public layout 和真实 successor state 用历史
V3.3 renderer 确定性绘制为 448 RGB；它不改变环境 transition。V-JEPA 只编码这些真实帧，
随后五个 seed-matched 冻结 T7 输出两 logits。缓存只保存 T7 logits 与身份 receipt，不把
模拟 successor 当事实输入。

本仓库只有上游代码合同，没有随包提交真实 checkpoint。服务器必须提供五个实际 V3.3
checkpoint，或先按旧协议重建；随机初始化、缺 seed 或另一个 reader 都不能冒充该上游。
V3.3 checkpoint 中 Predictor、DualTargetValue 和 controller 不进入本实验。

Fresh factual-WIN frames 上的 T7 正控失败时，history assay 没有已证明的视觉 headroom，
状态为 upstream assay indeterminate，而不是 HistoryGRU 负结果。

## 6. 训练与冻结

每个 seed 的主模型从对应 V3.3 HistoryGRU 初始化；T7 永久冻结，只训练 HistoryGRU。
同架构 scratch 使用相同数据、batch、optimizer、epoch 和 seed，作为初始化诊断。训练同时
覆盖 P2 与 P3，panel 总权重相等；root 内 priors、twins 和 prefix views 等权，避免 ordering
panel 因 prior variants 更多而获得双倍权重。

每个 seed 固定使用最终注册 epoch，不能按 selection/confirmation 选择最好 seed 或 epoch。
Selection 只在冻结网格中按 root-weighted NLL 选择对称 scalar temperature；五个 calibrated
概率对作算术平均。没有 abstention，所有 rows 保留在固定分母；NaN、schema 错误或推理
失败不是 abstention。

Freeze receipt 绑定 canonical config、协议、科学 Python 实现、五个 upstream checkpoint、
adapted/scratch checkpoints 和 calibration。Git commit 只记录 provenance，不要求 clean Git。
环境适配必须在 freeze 前完成；freeze 后改变科学实现必须建立新 receipt 并重新生成尚未
打开的 confirmation。

## 7. Replay arms

配置中的全部 arms 都必须完成：

- exact belief 与 structured-history oracle：下游和 prefix sufficiency 正控；
- adapted main：唯一主条件；zero-shot 与 scratch：来源诊断；
- level-reset/prior-only：history-blind headroom；
- last factual WIN T7：检验 GRU 是否超出最后单帧；
- key-event direction mask：删除 T7 颜色方向但保留 action/status/order/length；
- post-feedback tail mask：保留 P2 决定性事件和最终 WIN，只中和中间 teacher tail；
- opposite twin、same-target donor、history shuffle：方向、root shortcut 与时序诊断；
- reader-computed-but-blocked：reader 正常计算，但 planner 只收到 prior，排除旁路效应。

此外保存 exact-flipped belief 的 planner headroom probe，以及五个 leave-one-seed-out adapted
ensemble。它们是 root 内诊断，不能当独立样本。

每个 branch 从同一 fresh L2 state 开始，所有 belief source 使用同一 planner、router、cap、
target 和 factual updater。Branch 事件永不追加到 reader history。

## 8. 指标与统计

主要分数为 L2 cap-normalized cost efficiency：成功使用实际动作数，失败/timeout 使用共享
L2 cap。主估计量是同 root 下 adapted main 减 exact belief 的效率差，分别在两个 panel 计算。

聚合必须先把五 seed 形成注册 ensemble，再按 prior 权重聚合 target twins、root 内聚合 prior
variants，最后进入独立 root；不得把 seeds、twins、prefixes 或 steps 展平。统计使用按 36 cells
分层的 paired root bootstrap。次数、seed、CI、非劣 margin 和所有 gate 只见机器配置。

报告还必须包含：NLL、Brier、accuracy、ECE、过度自信错误、首 intent agreement、
reader-vs-reset carry、opposite-history route flip、P2、tail-mask、T7、structured oracle、
exact replay、flipped-belief headroom、LOSO、全 arms 分母与 factor-cell 异质性。

## 9. 资格状态

按下列互斥规则判定；前三项和 shortcut 优先，随后再区分区间不确定、跨 panel
迁移、完整资格与其余 reader 阴性：

1. `CONTRACT_INVALID`：泄漏、split/orbit、身份、freeze/freshness、prefix 配对、分母、
   no-writeback、非有限或 replay 任一有效性错误；
2. `ASSAY_INDETERMINATE_UPSTREAM_T7`：structured oracle 或 fresh T7 正控失败；
3. `ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM`：exact/reset/flipped 无注册 downstream headroom；
4. `VALID_TEACHER_POLICY_SHORTCUT`：P3 表面良好，但 P2 或 tail-mask 因果支持门失败；
5. `VALID_INCONCLUSIVE`：任一 panel 的主区间跨越注册非劣边界；
6. `VALID_CORE_ONLY_ORDERING_TRANSFER_FAILURE`：core 通过、ordering transfer 未通过，且主区间不属于上一项；
7. `QUALIFIED_STAGE1B_REPLAY`：两个 panel、因果支持、headroom、belief、闭环与 LOSO 全通过；
8. `VALID_NEGATIVE_READER`：assay 有效、且不满足以上专门状态的其余 reader 资格门失败。

性能差、collapse、某个 seed 失败或某个 control 方向错误都不是提前取消其余 arms 的理由。
只有实验信任性或不可恢复基础设施故障可以暂停。

## 10. 允许与禁止的结论

最高允许结论是：在注册二元 SwitchDoor、冻结 Stage 1A active-history 分布和 known symbolic
dynamics 下，adapted T7+HistoryGRU 能读取一次固定公共历史，为 L2 初始化足以驱动冻结
planner 的 post-feedback belief，并接近 paired exact-belief replay。

本实验不能说明：

- reader 能处理由自己决策生成的 live history 或在线分布迁移；
- reader 能在 query 内持续更新，或替换 pre-feedback `.1/.9` prior；
- 模型学会物理动力学、规则或开放目标；
- HistoryGRU 必然优于最后 WIN frame；
- JEPA 是必要原因；
- 已获得 ARC-AGI-3 或通用世界模型能力。

只有最终状态为 `QUALIFIED_STAGE1B_REPLAY`，才另建并冻结 Stage 1B-live 协议；不得用本轮
confirmation 再调 reader。

## 11. 工件与单 Markdown 回传

服务器保留 roots、prefix banks、frames、T7 logits SQLite、training logs、checkpoints、freeze
receipt、逐 branch trace、完整 rows、root aggregates、bootstrap payload、runtime metadata 和
artifact receipts。最终只传回 `STAGE_01B_REPLAY_SERVER_RETURN.zh.md`，且必须由本包 renderer
从 canonical score payload 与显式 runtime ledger 生成，末尾嵌入同源 JSON。Markdown 足以
做阶段决策，但不冒充 raw artifacts 已被传回或独立重评分。
