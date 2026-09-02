# SwitchDoor Stage 7P：并行 Planner 筛选与 fresh confirmation 协议

协议 ID：`switchdoor-stage7p-parallel-planner-screen-v1`

`src/switchdoor_stage7p/data/experiment.json` 是条件、seed、分母、统计和结果状态的唯一机器科学事实源。本文只解释
设计。源码、测试、smoke 或服务器适配完成都不是模型实验结果；只有服务器实际执行完整 S2、从
raw traces 精确重放并评分后，才有正式结果。

## 1. 唯一研究问题

本实验只问：在 Stage 7B 的 V-JEPA、P0 predictors、四个 V-cost heads、typed oracle rule、环境、
动作空间、real-history guard 和 episode cap 全部冻结时，事前登记并在开发选择 split 中选出的
planner-only challenger，能否在 fresh roots 上、同一 160-node ceiling 下，提高相对
`exhaustive_h3_mean4` 的完整 L2→L3 completion？

`legacy_d2_mean4` 只保留为历史参考。唯一主对比是：

```text
locked selected challenger - exhaustive_h3_mean4
```

selected-vs-legacy 是次要对比，不能替代主对比。

## 2. 固定项与明确排除

唯一改变的组件是 planner。以下组件全部冻结：环境和 RGB renderer、V-JEPA encoder、三个 base
family 的 P0、每个 base 的四个 V-cost heads、mean4 readout、typed oracle rule、五动作空间、
common real-history guard 和 episode cap。

本阶段：

- 不训练任何参数，不更新 checkpoint，不增加 head，不做 LoRA、LLM、RL 或联合训练；
- 不使用 Stage 7B score、capsule、diagnostics、raw traces 或 replayed episodes 来设计或选择；
- 只允许继承 Stage 7B 的 model-roster lock、historical exclusion union 和 confirmation root
  manifest，并验证其身份；
- 不改变 planner budget、seed domain、候选集合、排序规则、固定分母或结果判定。

正结果只支持这个冻结 SwitchDoor 设置中的 planner 改进；不能外推为 JEPA 普遍优于其他 world
model、开放规则发现、LLM 能力或 ARC-AGI-3 整体成功。

## 3. 三段式漏斗与信息隔离

### S0：离线宽筛

先生成 64 个 selection roots。每个 root 同时包含 canonical L2/L3；same/cross mapping、level、
snapshot 和 stochastic planner seed 都是 root 内嵌套重复，不是独立样本。

S0 在这些 roots 的 2,048 个 scorer-private reachable-state snapshots 上比较九个登记方法。确定性
方法每 snapshot 一次，三个 stochastic 方法每 snapshot 三个 seeds；预算对每个方法独立收费，物理
模型缓存只允许加速，不能给任何 planner 免费信息或额外 node。exact action cost 只交给 scorer，不能
进入 provider、planner 或 adapter。

每个 snapshot 必须在一次原子 batch 中同时写出 15 个 screen rows 和一个服务器私有 shared-node
receipt。receipt 绑定实际加载的 `c0` stack、当前 real latent SHA，以及该 snapshot 中所有物理成功
prefix 的有序 `(sequence, predicted-latent SHA, four member costs)` registry；缺失 prefix 按同一次共享
cache 已记录的 `ModelOutputError` 重放。receipt 不含 world state 或 exact action costs。shortlist 构造会
要求完整 2,048 receipts，用每个 registry 重新运行九个方法/登记 seeds，精确核对 action、logical node
count、failure 和 query trace，再用 scorer-private exact costs 重新计分。仅自洽或重新哈希的 screen row
不能进入 shortlist。

每个 scoring、deterministic-search、stochastic-search family 按 root-first 的事前排序各留下一个
方法。S0 shortlist 不是最终 winner。

### S1：同一 development selection split 上的 live selection

S1 **复用 S0 的同一批 64 个 roots**，因此 S0 与 S1 是一个 development selection split 的两个
子步骤，不是两次独立验证，也不能把 S1 写成 confirmation。

S1 在 `c0` 上完整运行七个 arms：两个 anchors、三个 family shortlist winners、
`online_error_gate_h1_h3` 和 `aspiration_history_h3`。每个 root × mapping 是一个 complete block，
总分母固定为 896 episode rows。五个 challengers 按 root-first completion、cost、cap rate、predictor
nodes 和 method ID 排序，锁定且仅锁定一个 challenger。即使五者都不优于 anchors，也必须按登记
规则选出一个，不能根据表现增加实验或停止后续 S2。

selection lock 发布前禁止生成 confirmation roots。

selection lock 同时发布 `selection_sampling_commitment_sha256`：它只由 shortlist/root/roster、
精确重放 outcome、候选汇总、ranking 与 winner 等稳定科学内容派生，不含 raw-trace hash 或运行时长。
S2 root RNG 使用这个 commitment；root manifest 仍绑定完整 selection lock。因此仅改变运维 provenance
不能“磨”出另一批 S2 roots，而真正改变 S1 科学结果会改变 S2 roots。

### S2：fresh confirmation

selection lock 后才生成 96 个 confirmation roots；它们必须同时排除上游 roots 和 S0/S1 selection
roots。S2 固定运行三种方法：

- `legacy_d2_mean4`：历史参考；
- `exhaustive_h3_mean4`：同 ceiling 主 anchor；
- locked selected challenger：唯一被确认的 challenger。

每个 root × 2 mappings × 3 frozen base families 是配对 block，block 内方法顺序确定性随机化；总分母
固定为 1,728 episode rows。不得用 S2 中间结果换 winner、换 roots、换 base 或重跑错题。

## 4. Episode 与执行合同

每行依次尝试 L2、reset history、再尝试 L3。每个 level 的 action cap 是 evaluator-private oracle
shortest length 的三倍；oracle 只计算 cap 和最终 exact score，planner/adapter 看不到 shortest plan。
成功 level 的 cost 是实际执行动作数，未成功 level 的 cost 是登记 cap，episode cost 为两者之和。

每个真实 decision 都执行以下顺序：

```text
fresh real RGB -> frozen encoder -> registered planner ranking
-> common real-history guard -> execute one real action
-> fresh real RGB/encoding -> online state update -> replan
```

`EpisodeRunner` 控制环境、renderer、typed rule、planner、seed、node budget、guard、动作执行、在线状态
和 receipt。预测 latent 只能进入当前搜索；不得进入真实 history。online state 只可由执行动作后的真实
反馈更新，并在 L2/L3 间重置。

非有限/shape 错误使当前编码或规划无有效输出时，固定执行 action 0 并保留在分母；它绕过 guard。在线
feedback readout 无效时不更新该方法状态。OOM、进程中断、
身份错绑、预算绕过、split 泄漏、trace/replay 不一致和固定分母缺失不是模型失败，必须 fail closed。

## 5. 统计、判定与结论边界

唯一独立单位是 canonical L2/L3 composite root。selection 与 confirmation 都先在每个 root 内平均
mapping/base 等嵌套重复，再在 roots 间估计。S2 使用 96 个配对 root differences、固定 seed 的
10,000-draw root-first paired percentile bootstrap 和 95% CI。

主 endpoint 是完整两关 completion fraction。主对比必须同时满足 completion estimate > 0、95% CI
下界 > 0；若还满足 H3-minus-selected penalized-cost estimate ≥ 0，结果才是
`CONFIRMED_SELECTED_PLANNER_COMPLETION_GAIN`。其他状态按 `src/switchdoor_stage7p/data/experiment.json` 固定解释，包括有效
阴性 `VALID_NO_CONFIRMED_PLANNER_GAIN`。不对主对比之外作多重性确认声明。

低分、CI 跨零、所有 challenger 为负、cost 不改善或 model-output fallback 较多都是应完整报告的
实验结果，不是停跑条件。只有科学合同、身份、split、预算、exact replay、固定分母或基础设施完整性
受到威胁时停止正常结果链。

## 6. 服务器数据边界

S0 snapshots/screen rows/shared-node receipts、roots、rosters、raw traces、RGB/latent/action/trajectory、逐
row/root 结果、checkpoint、score 和日志全部留在服务器。shortlist、selection lock 与 score 在服务器由
完整 S0 receipt 重放及 raw trace 精确重放产生。
允许转达的唯一标准产物是经 score 交叉验证的 aggregate-only result capsule；字段和验证方式见
`RESULT_CAPSULE.zh.md`。
