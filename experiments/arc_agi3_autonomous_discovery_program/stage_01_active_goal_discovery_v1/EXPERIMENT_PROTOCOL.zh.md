# Stage 1A 实验协议：已知动力学下的主动目标发现

状态：**事前注册草案；尚无本实验结果。**

本文件是唯一人类可读科学协议，`config/experiment.json` 是唯一机器可读科学事实源。
若二者出现歧义，以“不查看 confirmation 结果、先修正文档与配置并产生新提交”为处理
原则，不能在运行后选择有利解释。

## 1. 研究问题与声明边界

唯一研究问题是：

> 在 public symbolic state、移动/碰撞/按钮/门动力学和两个候选目标位置均已知，唯一
> 隐藏量为正确目标颜色时，public-only exact-belief planner 能否以低真实动作代价获得
> 事实反馈、更新目标 belief、完成 L1，并在 fresh L2 使用该 belief？

本实验可测量低遗憾闭环、事实 belief 更新、跨关 carry，以及公开非均匀先验是否按
Bayes 风险改变目标访问顺序。它不测量 learned reader、LLM、JEPA、RGB grounding、
未知动力学、开放规则发现或 ARC-AGI-3 能力。

## 2. 形式化任务

隐藏目标为：

```text
h ∈ {green, blue}
b(h) = P(h | 已观察到的真实事件)
```

世界模型 `T(s,a)` 的移动、碰撞、按钮开门和门通过语义完全已知。只有环境执行器拥有
`h`；公共 planner request 不含 target、twin、split、seed 或 scorer 字段。

进入任一目标都会得到事实事件：正确目标返回 `WIN`，错误目标返回 `CONTINUE`。只有
“真实动作新进入目标格”可更新 belief；普通移动的 `CONTINUE`、模拟 successor、no-op
均不能排除目标。

设从公共状态 `s` 首先访问目标 `c`，在可能世界 `h` 下完成任务的 exact 动作代价为：

```text
C(c,h) = 到 c 的最短合法动作
         + [c != h] × 从错误目标 c 恢复并到达另一目标的最短合法动作
```

`active_goal_main` 使用通用假设 rollout 计算：

```text
J_active(c) = Σ_h b(h) C(c,h)
a_active = argmin_c J_active(c)
```

`progress_only` 保持相同的两个 candidate intents、exact dynamics、路径规划器、tie-break、
controller 和 action cap，但遮蔽第一次目标反馈后的 continuation value：

```text
J_progress(c) = 到 c 获得第一次事实反馈的最短合法动作
a_progress = argmin_c J_progress(c)
```

所以主机制对比识别的是“完整 contingent recovery-cost objective 相对注册的一步反馈
代价启发式”的收益，不是一般意义的信息价值。`bayes_goal_teacher` 用不调用 active 的
`plan_to_intent` / `intent_cost` helper 的独立 exhaustive BFS 计算作为正控；
`active_goal_main` 不得直接调用 teacher selector/BFS。两个 intent 选择计算只共享已注册
环境物理；选定 intent 后仍按设计共用同一实际执行 router，使 arm 对比不混入 controller 变化。

## 3. 两个独立面板

### 3.1 `core_uniform`

先验为均匀分布。可逆二目标图中 active、nearest 与 progress 可能理论等价，因此主问题
是 active 相对 exact teacher 的 bounded-regret/noninferiority，以及真实反馈能否正确带到
L2。即使完全通过，也只能声明低遗憾闭环成立。

### 3.2 `prior_conditioned_goal_ordering`

同一 dyad 配对运行配置中的两个相反公开先验。布局生成与先验、target RNG 域分离；
exact 结构审计在任何 target 或 agent 结果之前计算 teacher/progress 决策分歧和 headroom。

两个先验的具体数值只见机器配置。它们在服务器运行和 confirmation root 生成前由纯符号
headroom audit 冻结：较弱的对称候选先验会使 teacher-progress 的 cap-normalized 结构
headroom 低于已经注册的 `0.02` SESOI，因而在没有查看任何 arm 轨迹或模型结果时改用
更强但仍标签对称的先验族。这是 assay 量纲校准，不是看结果后提高 active 分数。

这个面板只检验 prior-conditioned Bayes-risk goal ordering。由于访问绿/蓝都会同样完全揭示
隐藏 bit，它不构成“不同动作具有不同信息量”的非平凡 VOI 实验。

两个面板使用独立 root banks，各自分析，不能把跨面板差异当作配对因果效应，也不能把
两个 bank 合并扩大 n。

## 4. 数据、独立单位与随机化

一个 `root_id` 就是一个独立 dyad，包含两个 fresh layouts：L1 和 L2。两关 target 固定，
但布局不同。不存在“一个 dyad 由两个独立 roots 组成”的第二层计数；`root_id` 与
`dyad_id` 完全相同。

每个 panel/split 在下列 36 个结构格内精确平衡：

```text
4 topology × 3 probe-cost direction × 3 button position
```

Development、selection、confirmation 的独立 dyad 数、每格数量、seeds 和精度依据只以
机器配置为准。当前注册规模使 confirmation 每面板包含 2,304 个独立 dyads、每格 64 个；
36 个 cell 的结果只作异质性诊断，不逐格资格化。

目标 twins、两个 prior variants、arms、script orders、random repeats、两个 levels 和逐步
动作都是 dyad 内重复，均不扩大 n。聚合顺序固定为：

```text
orders/random repeats
→ target twins（按该 prior 的真实概率加权）
→ paired prior variants（等权）
→ root dyad
→ 36 cells 等权总体
```

所有 D4 等价布局属于同一 orbit，不能跨 split 或 root bank。布局 rejection 只使用可解性、
注册因子和 target-independent exact graph 条件，不读取 target assignment、agent score 或
运行失败；layout、panel、prior、target、arm order 和 random policy 使用分域 seed。

配置中的 `reversal-feasible band` 是事前、标签对称的结构筛选：对同一布局同时计算完整
注册先验族下的 exact teacher，要求每个先验的两个目标期望总代价差至少达到注册 gap，且
相反先验选择相反首目标。这个筛选对两个 panel 的所有布局一致执行；它只读取 geometry
与完整先验族，不读取某次 prior assignment、private target 或任何 arm 结果。因此正式人口
是该 eligibility-conditioned generator distribution，而不是所有 SwitchDoor 布局。

## 5. 条件与控制

七个 Stage 1A arms 必须并发重跑：

- `oracle_target`：唯一可看 private target 的可解性上界；
- `scripted_v33`：绿优先和蓝优先两个 target-blind 注册顺序；
- `random_legal_cycle_safe`：沿用历史 arm ID；每次需要新宏目标时，在当前可执行的公共目标
  intents 中随机选择，再使用与其他 arm 相同的 exact router，按配置重复；这个随机仅在
  factual belief 尚未解析时发生，一旦真实反馈把 belief 解析为 one-hot，L2 与其他公共
  baselines 一样利用该公开事实，而不是继续盲目随机；
- `nearest_first`：exact public graph 最近目标；
- `progress_only`：到第一次事实反馈的最短代价；
- `novelty_only`：最大化 candidate macro 中新公共状态数；
- `active_goal_main`：完整 posterior-weighted recovery cost。

因果/程序控制：

- `bayes_goal_teacher`：exact public teacher；
- `no_feedback_update`：事实反馈不写 belief；
- `level_reset`：L1 正常更新，进入 L2 时重置 prior；
- `prior_blind`：只在第二面板使用，首次决策强制均匀 prior，但仍允许事实反馈更新。

`nearest_first` 与 `progress_only` 在本任务上可以相同，这是注册的冗余语义正控，不是需要
隐藏的失败。历史 V3.3 数字不能替代 concurrent `scripted_v33`。

## 6. 运行合同

每一步严格执行：

```text
public state + belief + visit state
→ 为绿/蓝生成相同 candidate macros 与分项代价
→ policy 选择 intent
→ exact router 只提交一个 primitive action
→ 环境产生真实 successor/status
→ 仅按 factual goal event 更新 belief
→ 保存 trace 并重新规划
```

每个 root 的 per-level cap 是 L1/L2 中最坏 exact try-first-then-other 成本的最大值再乘注册
系数；同 root 的所有 levels、twins、priors、arms 和 repeats 使用同一 cap。失败或 timeout
不能因为较早停止而看起来更省动作，统一按 cap 计入固定分母。

## 7. 主要 estimands 与资格规则

### 7.1 公共分数

dyad completion-weighted oracle-normalized efficiency：

```text
若 L1 或 L2 未完成：E_dyad = 0
否则：E_dyad = clip(1 - (actual_actions - oracle_actions)
                         / (dyad_cap - oracle_actions), 0, 1)
```

L1/L2 cap-normalized cost efficiency：

```text
E_level = 1 - capped_cost / shared_per_level_cap
capped_cost = actual actions when completed, otherwise shared_per_level_cap
```

报告同时区分 `mean_real_actions`（实际执行动作数）与 `capped_action_cost`（失败按 cap
计分后的固定分母代价）；`excess_actions` 使用后者减 oracle cost，避免较早失败被误读为节省。

### 7.2 Core 主对比

```text
Δ_core = mean_root(E_dyad(active_goal_main) - E_dyad(bayes_goal_teacher))
```

按配置的 noninferiority margin 判断，并同时要求 active/teacher 在 L1/L2 的首 intent 完全一致。跨关 carry
是预注册支持门：active 相对 `level_reset` 的 L2 cost efficiency 达到配置阈值、区间下界大于
0，且 active L2 首 intent 的 target 方向正确率达到配置阈值。

### 7.3 Goal-ordering 主对比

```text
Δ_order = mean_root(E_L1(active_goal_main) - E_L1(progress_only))
```

正值表示 active 更节省真实动作。资格要求 point estimate、配对区间、结构性
teacher-progress decision-disagreement fraction、active-teacher 非劣性和 paired-prior route
flip 全部满足机器配置阈值；generic active 与独立 teacher 的 L1/L2 首 intent 还必须完全一致，否则
该程序正控不成立，面板为 `ASSAY_INDETERMINATE`。

除这两个 panel-primary contrasts 外，其他 arm、分层和 failure analyses 都是
secondary/diagnostic，不得替代主问题。

## 8. 统计方法

先按注册顺序聚合到 root dyad，再按 36 factor cells 做 stratified paired root bootstrap。
bootstrap 次数、seed 和 confidence level 在机器配置冻结。confirmation 的 2,304 个独立
dyads 对最坏二项比例的近似 95% 半宽约 0.0204；连续主效应必须在最终报告中同时给出实际
root-level SD、点估计和 bootstrap interval。

Selection 只在完整 pooled panel 上按冻结 tie order 选择一次最强非 oracle 描述性 baseline，
不逐 cell 选择，不选择 active checkpoint，也不修改 eligibility、阈值或主对手。Receipt
记录并在 confirmation 评分时重验 selection row digests/结果，以及 canonical config、本文档与
全部 `src/switchdoor_stage1a/*.py` 的组合科学实现 digest。Fresh confirmation 的两个 banks 都
必须晚于两个 selection receipts 中较晚的 freeze 时间单独生成。Git commit 仅作 provenance；
科学实现 digest 相同的无关 commit 变化会显示但不令实验无效。

## 9. 有效性检查

以下问题令相关 panel 或整次运行 `CONTRACT_INVALID`，不是模型负结果：

- split/D4 orbit overlap、重复或缺失注册行；
- private target 进入 public planner request，或 target twins 在首事实反馈前行为不同；
- 普通 `CONTINUE`、模拟 successor 或预测事件更新 factual belief；
- active/progress 的 candidate set、public costs、router、tie-break、cap 或 RNG 不同；
- 未做到一真实动作一重规划；
- target-dependent cap、按结果重抽 roots、换 seed、删失败行；
- scorer 不按注册嵌套顺序、固定分母和 root unit 聚合；
- trace 无法 exact replay、指标非有限、selection row/digest 无法重验，或 confirmation 早于
  全局 selection freeze。

Teacher/controller 没有注册 headroom，或 generic active 与独立 exact teacher 的程序正控不
成立时，相关面板为 `ASSAY_INDETERMINATE`，不能把它写成 active 的能力负结果。性能差、
某 arm collapse 或主要门失败不会取消其他注册 arms。

## 10. 结果状态与允许结论

- `CONTRACT_INVALID`：只修有效性问题并按同一协议重跑；不解释性能；
- `ASSAY_INDETERMINATE`：任务/teacher/controller 缺 headroom；保存结果但不解释主能力；
- `VALID_NEGATIVE`：实验有效，注册资格未通过；
- `VALID_INCONCLUSIVE`：区间无法排除无效或实际重要效应；不自动补样本；
- `QUALIFIED_LOW_REGRET_CLOSED_LOOP`：只支持已知动力学、exact belief 下的低遗憾闭环；
- `QUALIFIED_PRIOR_CONDITIONED_GOAL_ORDERING`：在上一结论基础上，支持注册条件分布内的
  完整 recovery-cost ordering 优于特定 first-feedback-cost heuristic。

任何状态都不支持 learned reader、JEPA 增量、未知机制发现、通用世界模型或 ARC-AGI-3。

## 11. 最小工件与单文档回传

服务器保留：config/commit 身份、root banks 与 data audit、selection receipts、逐步 factual
trace、完整 rows、root aggregates、bootstrap/scoring payload、runtime metadata 和日志。
可以使用更适合服务器的流式存储或并行实现，但必须保持 row identity、语义和 golden replay。

最终只回传 `STAGE_01_SERVER_RETURN.zh.md`。它必须由报告 renderer 从正式 score payload、
artifact receipts 和 runtime metadata 生成，包含身份、有效性、分母闭合、全部 arms、主对比、
资格、controls/headroom、工程适配、协议偏差、claim boundary、下一步和机器可读 JSON。
单 Markdown 足以做本阶段决策，但不冒充已把 raw artifacts 传回并独立重评分。
