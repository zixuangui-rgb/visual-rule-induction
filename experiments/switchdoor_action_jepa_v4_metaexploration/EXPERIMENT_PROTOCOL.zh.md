# SwitchDoor Action-JEPA V4：参数化元探索资格实验

固定枚举、规模、随机种子、模型维度、优化预算、阈值和条件定义只以
`config/experiment.json` 为准。本文解释这些注册项为什么存在以及允许支持什么结论。

## 唯一研究问题

V3.3 已证明冻结的历史接口能从真实证据中保持目标信息，并通过冻结控制链改变后续
路线。V4 只问：

> 一个离线训练、测试时冻结的 MetaExplorer，能否把任务族中的非确定性视觉背景经验
> 内化为探索先验，在未见布局组合的第一关中比最强非学习基线更省真实动作，并把
> 自己获得的事实证据用于后续关卡？

本轮不检验新物理规则发现。按钮开门机制、动作空间、目标反馈和低层控制器均固定。

## 为什么必须加入非确定性 context

若两个目标先验各半、网格可逆，并且访问任一目标都会完全揭示隐藏 bit，则先访问
绿色的期望代价与先访问蓝色的期望代价分别为：

```text
d(start, green) + p(blue) d(green, blue)
d(start, blue)  + p(green) d(blue, green)
```

在等先验和对称距离下，两者只差起点距离，因此“先去最近目标”已经是 Bayes 最优。
这样的任务无法检验学习到的探索先验。

V4 因而在按钮内部加入一个不改变物理过程的中性色图案。图案只改变任务族中的目标
先验，不确定地偏向某个目标，绝不确定目标答案。确切图案和先验见机器配置。模型需要
从训练任务中学会这种统计规律；一旦真实 `WIN/CONTINUE` 反馈出现，在线 belief 再由
事实更新。阳性结论因此严格限定为“context-conditioned amortized exploration prior”，
而不是任意未知规则发现。

## 任务、孪生和加权 estimand

一个独立 root 是共享同一隐藏目标 bit 与 context 图案的一整个 L1–L5 game。每关布局
不同但注册难度范围一致；目标正确返回 `WIN`，目标错误返回 `CONTINUE` 并允许恢复。
测试期间不更新权重。

每个 root 同时生成绿色正确和蓝色正确两个反事实孪生。二者的五关布局、图案、物理
动态和 RGB 相同；在相同行动下，首次目标反馈前的观察与公开历史必须逐项相同。孪生
不是独立样本，也不等权平均：若当前图案的注册先验为 `p_c`，root 内 estimand 使用：

```text
p_c × green-twin metric + (1 - p_c) × blue-twin metric
```

训练损失使用同一权重。这样既保留反事实泄漏检查，又忠实估计注册任务族，而不是把
任务族强行改回等先验。

## 数据划分与泛化面板

完整 root、两个孪生、全部关卡和 D4 等价布局必须处于同一 split。
train、selection 和 confirmation 互斥，并排除配置列出的先前 SwitchDoor bank。

布局由拓扑、`probe_cost_direction` 和按钮位置三个公开因素组合而成。其中
`probe_cost_direction` 只表示从 level start 到绿/蓝目标的 exact direct route cost 谁更低，
完全不引用 context prior：

- `C-ID` 使用训练出现过的完整组合，只作同分布诊断；
- `C-Compose` 的单因素和两两组合均在训练中出现，但完整三元组合未出现；这是唯一
  正式资格面板。

每个完整 root 只分配一个注册 factor triple，L1–L5 的具体布局分别 fresh，但都满足该
triple。因此一个 root 只属于一个 composition cell，不会在五关内部混合 ID/Compose。

非对称成本布局在分配图案前还必须通过一个颜色对称的 feasibility filter：分别假设较远
颜色拥有注册的高先验时，exact public-state try-first teacher 必须选择该较远颜色。该
检查同时针对两种颜色执行，不能读取 root 最终分到的图案。之后才在每个 split、每个
exact factor triple 内独立分配图案；正式 `C-Compose` triple 内图案严格平衡，其余 strata
遵守配置给出的离散余数界限。由实际图案和几何组合得到的 `aligned`/`reversal` 只作
audit 字段，绝不参与 split 或布局生成。每个非对称 triple 都必须同时出现两类。

去掉 motif 后，每个公开 factor stratum 的有效 `p_green` 应回到注册的对称值。surface
baseline 在每个 split、每个 exact factor triple 内计算遮住 motif 后的平均 `p_green`，并
报告只靠该平均值猜目标所能达到的乐观准确率。正式 `C-Compose` 必须精确回到 chance；
其余 stratum 按配置中的离散余数界限报告。这是 shortcut audit，不参与 baseline 选择或
资格结论；违反注册平衡属于数据合同失败。

`context_blind` 只改变 MetaExplorer
的视觉输入：真实环境、canonical RGB、冻结低层候选/分数、物理、反馈、root 权重和
动作上限均不变；仅把送入 MetaExplorer real-event visual adapter 的同状态画面换成训练
中存在的中性图案反事实渲染。所有反馈前与历史画面一致处理，action/status/boundary
仍为事实。因此它是配对、物理不变且视觉输入分布内的 prior 消融，不把冻结低层模块
的图像分布变化混入主比较。实现必须核对：给定相同物理状态、公开历史和 intent，两
条件的低层 query、候选分数、合法动作和 action cap 完全一致。

## 冻结来源与唯一训练对象

V4 必须读取完整 V3.3 confirmation report，重新计算其资格门，再把每个报告 receipt 与
实际 checkpoint 逐 seed 重绑定。只接受注册的 `history_qualified_for_v4` 来源。

冻结并记录前后身份的组件包括：

- V-JEPA encoder 身份和 T7 reader；
- Predictor、DualTargetValue 与 residual scale；
- exact cycle-aware 低层控制器；
- V3.3 HistoryBeliefHead，后者只作正控和 provenance，不把 hidden feature 交给 V4。

V4 唯一可训练对象是 `MetaExplorer`：

```text
DeltaEventEncoder
        ↓
OnlineBeliefCalibrator（green / blue / unknown）
        ↓
ExperimentSelector（GO_GREEN / GO_BLUE 的两个 preference logits）
```

三部分在 V4 内联合训练，梯度不得进入任何来源组件。教师 Q 是预期剩余真实 primitive
action 数的负值；学生只蒸馏其排序，输出 larger-is-better preference logits，不把绝对值
解释为校准后的动作成本。

真实事件特征采用唯一注册 recipe：从 seed-matched frozen T7 取 output MLP 之前的
attention-pooled hidden `h`。执行动作的 token 为 `concat(h_after, h_after-h_before)`；
`LEVEL_START` 为 `concat(h_current, 0)`。所有特征 detach，并绑定 T7 state hash、hook
身份和真实访问帧 receipt。V3.2.1 正式资格化的是事实 WIN 帧的两 logits，而不是该
hidden 或非 WIN/LEVEL_START 输入；因此本接口的可用性由 V4 结果检验，不能冒充上游
已有能力。

## 在线信息与动作闭环

MetaExplorer 只接收配置注册的真实事件特征、实际动作、事实 status、level boundary、
有效长度、公开重访计数和两组候选特征。它不接收 target bit、坐标、oracle 距离、cell、
root、teacher 标签或规则文字。

首次 intent 之前也必须看到真实初始画面：每关先写入一个 `LEVEL_START` 观察 token，
其中 action 为只属于事件接口的 `NO_ACTION`、status 为事实 `CONTINUE`、boundary 有效，
绝对视觉槽来自当前真实 RGB，delta 槽为零。环境仍只有原注册 primitive actions；
`NO_ACTION` 不执行环境转移、不消耗真实动作预算。这样图案可在第一项探索决策前进入
模型，同时不会把私有 motif ID 或 target label 直接输入 forward。该 token 的 transition
event supervision mask 为 false，不进入事件分类损失，但可以承载 belief 和 intent 损失。

三类 belief 的语义固定：任何真实观察之前的 cold start 是纯 `unknown`；读过真实
`LEVEL_START`、但还没有目标反馈时，teacher target 是 context 给出的两目标 posterior，
`unknown` 为零；首次目标 `CONTINUE/WIN` 已逻辑确定答案后，target 变为事实 one-hot，
并由 `carry_all` 跨关保持。`unknown` 不是熵、置信度或第三种目标。

每执行一个真实 primitive action：

```text
真实后继观察
→ 更新事件与 belief memory
→ 重新比较两个高层 intent
→ 冻结 Predictor / Value / cycle-aware 执行一个 primitive action
```

只有真实执行事件能更新 memory。预测后继只能参与动作比较，不能写成事实。低层
cycle-aware 计数在每关和每条件开始时清空，避免把上一张地图的状态身份带入下一关。

## Public-history Bayes teacher

教师可以读取公开图案、公开物理状态、合法动作和真实历史，但不能读取私有 target bit。
它输出公开历史下的精确 posterior、两个高层 intent 的 legal-graph Try-First-Then-Other
参考 Q 和全部并列最优 intent。Q 保存为期望 primitive-action cost 的负值，越大越好。
教师只对这套公开图高层 cost reference 精确；它不模拟冻结 learned cycle-aware controller
诱导出的完整闭环，也不声称是全系统全局最优策略。教师条件的真实效率仍由共享冻结
低层控制器实际执行后测量。
全知 oracle 另行实现，只用于可解性和效率上界，不能生成训练标签。

图搜索实现可以在内部返回正 cost，但数据、训练与报告中的 `teacher_q` 必须存其负值，
高层选择统一使用 argmax。

在首次区分性事实反馈前，同一 root 两个 target twins 的教师 posterior、Q、最优集合和
学生输出必须一致。任何违反都按目标泄漏处理。

## 训练合同

训练分为注册的三段：

1. 用教师、随机和固定启发式的真实轨迹训练事件识别与 soft belief；
2. 在同一五类完整轨迹来源、全部 train roots、五关和成对 twins 上蒸馏教师的两个
   negative-cost 排序与并列最优集合，而不是只模仿一个任意 tie-break；学生输出只是
   larger-is-better 的 preference logits，其绝对值不解释为校准后的动作成本；
3. 运行固定轮数 DAgger，在学生实际到达的状态上查询 public-history teacher，并按注册
   规则累计训练集。

每个 batch 保持 target twins 成对，并按 context prior 加权损失。所有训练 seed 使用
固定最后更新的 checkpoint；selection 不选择 seed、epoch 或 checkpoint。本轮不运行
PPO、policy gradient 或测试时训练，也不因性能低提前停止任何注册训练或评估条件。
单个 seed 从第一段到第八轮 DAgger 始终复用同一个 AdamW optimizer 及其 moments；
学习率恒定为配置值、无 warmup，也不在阶段或轮次边界重置优化器状态。
两段静态训练都采用确定性完整覆盖：每 64 次更新恰好遍历 4096 个不同 roots 一次；
8192 次更新内每个 root 出现 128 次，其 25 个 source×level 组各出现 5 或 6 次。
DAgger 将同一 root 的绿、蓝 target twins 并行视为一个配对单位，并严格沿真实五关顺序
运行。当前关的两条记录都保留；只有两条 twin 都事实 `WIN` 才共同进入下一关，任一
twin timeout 或失败后就共同停止，不可达的后续关绝不伪装成 student-reached state。
因此每个 root 每轮贡献 1--5 个 paired groups；固定更新预算只从累计的真实可达组取样。
三段训练与 DAgger 的 selector candidate 一律来自冻结 Predictor 的 predicted successor；
历史 event feature 始终来自实际执行后的真实观察。RealNext 只在注册评估 panel 定位，
不进入训练。

## 条件与唯一变化项

所有条件共享相同 roots、真实动作上限、primitive action 空间和冻结低层执行器。完整
枚举与逐项定义见配置。主要类别是：

- 非学习基线：随机、最近目标、访问计数和固定 Try-Both；
- 正式模型：`carry_all`；
- 机制干预：`context_blind`、每关 reset、真实同目标 donor、相反目标历史；
- 描述性消融：无循环 memory、把 MetaExplorer 候选槽 0–4（含由 Predictor/Value
  选择出的动作计数）中和为零、hidden common-mode mask；低层控制器仍使用 Predictor；
- 正控和上界：public-history Bayes teacher、正/反 one-hot intent 的冻结链路正控，以及
  使用 exact path 的 clairvoyant oracle。

非学习基线只能在 selection 的注册面板上按 L1 Discovery AUC 选择一次；数值完全相同
才用注册顺序。confirmation 后不得换对手。

`nearest` 与 `count_novelty` 的高层距离使用公开地图的 exact legal graph，而不是冻结
Predictor 的近似分数；它们仍不知道 target bit，并与 teacher 共享同一个冻结低层执行
器。这样 teacher headroom 不能由一个刻意弱化的距离估计基线制造。

所有非学习基线在尚未得到目标反馈时，都只在关卡开始选择一次 first-probe intent 并
commit；每个 primitive step 只让共享低层控制器重规划。它们不会逐步重抽或在两个目标
间抖动。`CONTINUE` 后切到另一目标；目标已由事实确定后，后续关卡直接复用该事实。

`same_target_donor` 在同 split、同 composition cell 内按 root ID 固定组成不相交 dyad，
双向交换相同 target、source seed 和已完成关卡的真实 memory。它是分布内的跨布局证据
复用检验，不能按结果挑 donor。

`history_masked` 的孪生 hidden 平均可能生成训练分布外状态，因此只用于定位，绝不参与
资格结论。

评估不是条件、successor 和 cell 的全笛卡尔积。机器配置注册四个 panel：
selection 只比较非学习基线；正式 confirmation 在 `C-Compose/canonical/predicted` 跑
全部条件；RealNext 跑与五项资格 estimand 对应的接口定位条件，包括同目标 donor；
`C-ID` 跑同一组最小核心诊断条件。
每个 panel 已注册的全部行不论性能都必须完成，未注册组合不生成也不解释。

## 指标、动作预算与固定分母

若 L1 在动作上限 `B` 内第 `t` 个真实 primitive action 首次返回 `WIN`：

```text
L1 Discovery AUC = (B - t + 1) / B
```

失败或超时为零。跨关效率沿用：

```text
success × (clairvoyant oracle steps / actual real steps)^2
```

动作上限由每个 root 最坏合法 Try-Both 恢复路线乘配置因子得到，所有条件相同。所有
注册失败、超时和无效行保留在固定分母中。内部 rollout 不计真实动作，但必须报告次数、
耗时和每个真实动作的规划计算量。

## 统计合同

唯一独立单位是完整五关 root。关卡、target twins、训练 seed、评估重复和
primitive transitions 都是 root 内重复，不能扩大样本量。

正式比较先在 root 内按 context prior 聚合 twins，再平均注册评估重复。凡经过冻结
Predictor、DualTargetValue 或 cycle-aware controller 的条件，都在相同五组
V4-training-seed ↔ V3.3-source-seed 上运行并按 seed 配对；LOSO 从比较两侧删除同一组。
随后按 composition cell 分层做配置指定的配对 percentile root bootstrap。
donor 效应以不相交 root dyad 为 bootstrap 单位。所有正式模型效应还逐一执行
leave-one-training-seed-out 点估计。

## 正控、资格门和状态

来源身份错误属于 `source_not_qualified`，不得继续声称 V4 使用了合格来源。其余性能
不佳仍是有效结果，所有条件照常跑完。

在解释 MetaExplorer 前必须通过：来源重绑定、全部地图可解、target-twin 证据前不变、
正式非对称 triple 的派生 aligned/reversal 覆盖、Bayes teacher 相对 selection 所选基线
具有正式 headroom，以及冻结组件前后不变。任何非来源正控失败，状态为
`exploration_assay_indeterminate`，不能把失败归因给学生。

还必须从同一个注册 L2 初始状态复制出两条彼此独立的路由探针，各自清空
cycle-aware 计数，再分别把正确和相反 one-hot intent 交给冻结 Predictor/Value/controller
链。探针不依赖 L1 是否完成，到达被指定的可见目标就停止；相反目标处的事实状态即使是
`CONTINUE`，也应记为路由到达。只有两条探针分别首达各自指定目标，才记方向翻转正控为
成功。该正控失败时，学生 opposite-history flip 不可解释。clairvoyant oracle 使用 exact
path，不能替代这一冻结部署链正控。

正控通过后，正式 `C-Compose / canonical / predicted` 面板必须同时满足：

1. `carry_all` 的 L1 Discovery AUC 高于 selection 所选非学习基线；
2. `carry_all` 高于 `context_blind`，证明图案先验提供额外收益；
3. L2–L5 上 `carry_all` 高于逐关 reset；
4. 相反历史使 L2 首达目标方向按注册定义翻转；
5. 真实同目标 donor memory 高于逐关 reset；
6. 每次去掉一个训练 seed，以上点效应仍在注册阈值的合格一侧。

区间方法和阈值见机器配置。全部通过才得到
`metaexploration_qualified_for_v5`；否则为 `metaexploration_not_qualified`。

## 预注册解释路径

- Bayes teacher 没有 headroom：任务仍不足以检验非平凡探索，不能解释学生；
- oracle-intent 冻结链正控失败：先修 Predictor/Value/controller，不解释学生方向门；
- 静态 event/belief 训练从头到尾不动：优先定位新 T7 pooled-hidden 事件接口或优化链，不能把失败单独归因于探索策略；该诊断不允许补训或改变正式资格结果；
- teacher 有 headroom，但模型只在 `C-ID` 提升：学习了训练组合，未组合泛化；
- `context_blind` 不降：不能声称参数内化了注册 context prior；
- L1 提升但 carry 失败：探索先验有效，跨关 belief 保持失败；
- own-history 有效但 donor 失败：可能依赖 root 或轨迹捷径；
- opposite 不翻转：历史内容没有因果改变目标方向；
- real successor 好而 predicted 差：优先修 Predictor 接口；
- `no_predictor` 与完整模型相同：可以支持元探索，但不能声称 Predictor 必要；

不得删 root、删失败、补训、换 baseline、换 checkpoint，或看过 confirmation 后改变
阈值、context 先验、孪生权重和正式面板。

## 必须保存

- 数据生成、D4/跨 split/前序 bank 不重叠和 target-twin 不变性 audit；
- 每个真实事件、teacher posterior/Q、学生 event/belief/preference logits、intent 和
  primitive action；DAgger 的不可重建 student-reached 事件必须增量写入带索引的紧凑
  shard，并绑定采集前 checkpoint hash，不能只留在进程内存；
- 每个 root/twin/level/seed/condition/mode/view 的原始 episode 行和 context 权重；
- V3.3 report 重算、逐 seed checkpoint/state hash 重绑定与冻结前后 receipt；
- 三阶段训练曲线、加权 sampler receipt、每轮 DAgger 覆盖和固定末 checkpoint；
- baseline selection、固定分母、root/dyad bootstrap、LOSO、正控、失败阶段和最终状态；
- selection/confirmation 的冻结动作分数表、原始 action trace 及二者 SHA，使落盘报告仍可
  独立重放 exact cycle-aware 决策；
- 实际环境、工程适配和任何协议偏差。

## 结论边界

阳性结果最多证明：在固定 SwitchDoor 物理规则与共享冻结低层控制器下，MetaExplorer
学会了任务族中一个非确定性视觉 context 与目标概率的关系，能据此降低未见布局组合
的首关期望探索代价，并把真实反馈得到的目标 belief 跨后续布局复用。

它不证明 primitive-action 级开放探索、新物理规则或成功条件发现、LLM 推理、全系统
端到端学习、test-time weight update、JEPA 必要性、ARC-AGI-3 完成或通用智能。
