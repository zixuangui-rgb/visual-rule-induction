# SwitchDoor Stage 7F：快速 Planner Race 协议

协议 ID：`switchdoor-stage7f-fast-planner-race-v1`

`src/switchdoor_stage7f/data/experiment.json` 是唯一机器科学事实源。本文解释设计，不复制成第二套可改
配置。代码、单元测试、服务器 readiness 或部分运行都不是模型结果。

## 1. 研究问题与固定组件

唯一研究问题是：不重新训练、不改变 world model 时，哪一个已登记 planner 应成为冻结
`c0 + mean4` SwitchDoor stack 的 development default？

唯一自变量是 planner。环境与 RGB renderer、V-JEPA encoder、`c0` P0 predictor、`s0..s3` 四个
V-cost heads、mean4 聚合、typed oracle rule、五动作空间、real-history guard 和每关 action cap 全部
冻结。禁止新训练、checkpoint 更新、LoRA、LLM、RL、head 调参和联合优化。

这是低成本开发选择，不是 formal superiority confirmation。H3 anchor 可以获胜；如果 challengers
不稳定，不得为了得到 challenger 而改变规则。

## 2. 上游隔离与一次性样本承诺

Stage 7B/7P 的部分 scores、traces、diagnostics 和中间排名不得用于本实验选择。Stage 7F 的 exclusion
union 必须包含：

1. Stage 7P selection exclusion union 中已经继承的全部 Stage 7B 历史 orbits；
2. 已经生成或暴露的全部 Stage 7P selection roots；
3. 若 Stage 7P confirmation roots 已经生成或暴露，也必须全部加入。

服务器必须在任何 Stage 7F 模型调用前，按两个相互独立的登记 seeds 一次性生成 8 个 development
roots 与 16 个 confirmation roots，再生成 128 个 F0 snapshots，并发布一个 population commitment。
两组 roots 彼此 fresh、相对上游 exclusion fresh，L2/L3 分别严格 D4 平衡。

F2 roots 的内容不依赖 F0/F1 结果；F2 roster 只有在 F1 top-2 锁定后才能组装。这样把样本承诺与自适应
候选选择分开。

## 3. F0：离线 family screen

8 个 development roots × 2 mappings × 2 levels × 4 个确定性 hash-ranked reachable、nonterminal、
solvable snapshots = 128 snapshots。每个 snapshot 用九个继承自 Stage 7P 的 static planners 各跑一个
登记 seed，总分母 1,152 rows。

exact action costs 只能在 planner 完成动作选择后由 scorer 使用，不能进入 adapter、prefix cache 或
搜索。每个方法按自己的 logical node budget 计费；同一 snapshot 的方法可共享物理 prefix trie。

三个 challenger families 分别是 scoring、deterministic search、stochastic search。每个 family 在
8 个独立 roots 上先平均 root 内的 16 个 snapshots，再按以下固定字典序留下一个方法：

```text
lower mean exact-action regret
> higher exact-optimal-action rate
> lower logical predictor nodes
> method_id
```

两个 anchors 在 F0 运行用于校准，但不占 family winner。

## 4. F1：development closed-loop race

F1 复用相同 8 个 development roots，运行两种 mappings 和七个方法：`legacy_d2_mean4`、
`exhaustive_h3_mean4`、三个 F0 family winners，以及 `online_error_gate_h1_h3`、
`aspiration_history_h3`。总分母为 8 × 2 × 7 = 112 episode rows。

每个 root × mapping 是 complete block，block 内方法执行顺序按登记 seed 确定性随机化。必须完成全部
112 rows 后才能选择；不允许 performance early stop。

top 2 只能从五个 challengers 中产生，两个 anchors 不能入选。先在同一 root 内平均两种 mappings，
再跨 8 roots 汇总，固定排序为：

```text
higher full-two-level completion
> lower penalized primitive-action cost
> lower cap rate
> lower logical predictor nodes
> method_id
```

即使所有 challenger 都弱于 anchors，也按规则锁定两个 challenger 进入 F2；这不会自动宣称它们更好。

## 5. F2：预承诺 fresh confirmation

F2 使用开始时已固定但从未用于 F0/F1 的 16 个 confirmation roots。F1 lock 后只组装三种方法：
`exhaustive_h3_mean4` 与 locked top 2 challengers。两种 mappings 全部运行，总分母为
16 × 2 × 3 = 96 episode rows。

必须完成 96 rows 后按与 F1 相同的 root-first 排序选 development winner。这里 H3 是平等候选，可以
保留默认位置；`legacy_d2_mean4` 不进入 F2，以减少无关成本。

## 6. Episode、失败与计算合同

每个 episode row 依次完整尝试 L2、重置 history、再尝试 L3。每关 cap 是 evaluator-private oracle
shortest length 的三倍。成功关卡 cost 是执行的 primitive actions 数；未完成关卡 cost 是固定 cap。
oracle path、future state 和 exact labels 不得被 planner 或 adapter 看到。

每个 decision 的真实顺序是：

```text
real RGB -> frozen encoder -> planner over one-edge P0 trie
-> common real-history guard -> execute real action
-> fresh real RGB/encoding -> optional online feedback -> replan
```

P0 条件编码固定为 `0..4 = UP, DOWN, LEFT, RIGHT, INTERACT`，typed rule 固定为
`0 = same_color, 1 = cross_color`；它们不是服务器可适配项。

fresh real encodings 必须有 finite CPU audit view。搜索中的 predicted latents 保持 opaque/on-device，不做
逐 node CPU copy 或 hash。`advance(parent, action, typed_rule)` 必须恰好执行一个 P0 edge；prefix cache
不得把 full prefix 从起点重复 rollout。

online error gate 继续使用 Stage 7P 的同一个 normalized RMS：
`rms(float64(z_pred)-float64(z_obs)) / max(rms(float64(z_obs)), 1e-6)`，阈值 `0.20`、窗口 4；
adapter 不得改用 cosine/L1 或其他公式。

规划前的模型输出非有限、shape 错误或编码无效时，当前 decision 固定执行 action 0，并保留在分母。
真实动作已经执行后的 online feedback 输出失败不能追溯修改动作：该次状态不更新，单独记录
`feedback_output_failure` incident 并保留在分母；它不会静默伪装成正常 feedback。一次失败的物理
predictor 尝试可以使 `physical_edges = successful_logical_nodes + 1`。OOM、I/O、进程中断、模型
身份错绑、预算绕过、数据泄漏、trace/replay 不一致或固定分母不全属于基础设施/科学合同失败，必须
停止正常结果链，不能伪装成模型表现。

## 7. 统计与结果状态

独立单位是 canonical L2/L3 composite root；mapping、level、snapshot、decision 和 seed 都是 root 内
嵌套重复。F2 对每个 challenger 相对 H3 的 completion 差使用 16 个配对 root differences、固定 seed、
10,000-draw root-first paired percentile bootstrap。区间只描述小样本不确定性，不是 formal
superiority test。

最终状态只有：

- `H3_RETAINS_DEVELOPMENT_DEFAULT`：F2 排序第一是 H3；
- `CHALLENGER_SELECTED_CONSISTENTLY`：challenger 排序第一、same/cross 两层 winner 都与总体一致、
  相对 H3 completion 区间下界大于 0，且 winner 没有 feedback-output failure；
- `CHALLENGER_SELECTED_WITH_HIGH_UNCERTAINTY`：challenger 排序第一但不满足上一条的一致性证据；
- `INVALID_EXECUTION_CONTRACT`：科学合同或基础设施完整性失效，此状态不能由正常 score 假装产出。

低分、H3 获胜、CI 跨零或模型 fallback 较多都是有效结果，不是无效执行。

## 8. 数据与结论边界

raw roots、snapshots、RGB、latents、trajectories、actions、逐 row/root 结果和运行日志留在服务器。
只允许转达 `score-f2` 生成的 aggregate-only report。

结果只支持当前冻结 `c0` stack、当前 SwitchDoor development distribution 的默认 planner 选择；不支持
formal superiority、`c1/c2` robustness、ARC-AGI-3 泛化、JEPA 因果优势或开放规则发现。
