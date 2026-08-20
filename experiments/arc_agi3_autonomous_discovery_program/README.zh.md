# ARC-AGI-3 自主发现与规划实验主线总纲

> 状态：新实验主线的项目总纲，尚未产生本主线的实验结果。
>
> 创建日期：2026-08-20。
>
> 目标：让 agent 在没有规则说明、没有目标标签、且真实环境动作有成本的条件下，
> 通过主动探索积累证据，形成可检验的规则信念，并据此规划和完成任务。

本文档是后续一系列实验的入口，负责记录：既有证据、当前总判断、模块边界、
阶段依赖和实验设计原则。它不是任何单个实验的机器事实源，也不追认旧实验中
没有真正完成的能力。每个阶段开始实现时，必须在自己的子目录中另建：

- `README.zh.md`：人类可读说明与运行交接；
- `EXPERIMENT_PROTOCOL.zh.md`：不可在结果出来后改写的科学合同；
- `config/experiment.json`：该阶段唯一的机器科学事实源；
- `CLAUDE.md` 或等价执行说明：科学不变量与工程可适配项；
- `src/`、`tests/` 与结果工件目录。

旧实验的协议与结果保持原样。本总纲只总结它们，不反向修改其问题、门槛或结论。

---

## 1. 我们现在究竟要解决什么

ARC-AGI-3 给 agent 一个新的交互环境，但不告诉它规则和目标。agent 需要自己：

1. 看懂当前画面中有哪些对象、位置和可用动作；
2. 选择少量真正值得执行的探索动作；
3. 从动作前后的真实变化中推断环境机制和胜利条件；
4. 在多条仍可能成立的规则之间保留不确定性；
5. 用当前规则信念规划后续动作；
6. 遇到反例时修正规则与计划；
7. 以尽可能少的真实环境动作完成越来越难的关卡。

因此，我们的核心目标不是“把整段历史交给 LLM，让它猜一句规则”，也不是
“给当前截图和一句规则，让网络直接输出一个动作”。真正要建立的是下面这个
可验证闭环：

```text
真实观察 o_t 与当前可用动作
  -> 视觉状态与对象/事件事实
  -> 一组带权重、可执行、可证伪的规则假设
  -> 每条规则下分别模拟候选动作或短计划
  -> 按通关进展、消歧价值、动作成本和风险选择一个真实动作
  -> 得到真实观察 o_(t+1)
  -> verifier 用真实变化更新/淘汰规则
  -> 重新规划
```

官方对 ARC-AGI-3 的定义也强调：无说明、主动探索、建模、目标发现、规划和
执行；评分同时看完成度与相对人类的真实动作效率。内部推理与模拟可以多做，
但每一次真实环境交互都会计入动作成本。因此这条主线的原则是：

> **内部多想、多模拟；外部少试、试得有信息。**

---

## 2. 三个模块，以及为什么研发顺序不能照模块编号硬接

用户层面可以把系统理解为三个模块：

| 模块 | 输入 | 输出 | 核心责任 |
|---|---|---|---|
| 1. 读规则 | 已发生的真实观察与动作事件 | top-k 类型化规则假设及证据 | 提议“世界可能怎样工作、什么可能算成功” |
| 2. 规则加入规划 | 当前状态、候选规则、候选动作 | 每条规则下的后果、计划与价值 | 让规则真正改变动作，而不是只生成文字 |
| 3. 信息不足时规划 | 当前 belief、风险和动作成本 | 最值得执行的探索动作 | 主动制造能够区分规则的真实证据 |

运行时三者形成闭环，但研发时不能一口气全部训练。否则失败后无法知道是：

- 规则根本没读对；
- 规则读对了但 planner 没有使用；
- planner 会用规则，但探索动作没有产生有效证据；
- 视觉/世界模型预测错；
- 或只是 LLM 输出格式不稳定。

所以本主线采用以下验证顺序：

```text
先用精确 belief 验证主动探索
  -> 再用 oracle 可执行规则验证 rule-to-plan
  -> 再单独训练/验证规则 reader
  -> 最后冻结接口后接成完整闭环
```

也就是说，研发顺序是“模块 3 的最小版本 -> 模块 2 -> 模块 1 -> 集成”，
而不是先做一个巨大 LLM reader 再期待下游自然工作。

---

## 3. 证据等级：结果、报告和实验包必须分开

本文使用三种证据标签：

| 标签 | 含义 |
|---|---|
| **可复算结果** | 当前工作区保留了机器可读结果或足够原始工件，可以本地重新计算关键指标 |
| **服务器报告结果** | 服务器实际运行过，当前能从用户保存的报告/截图读取数值；但原始 JSON、checkpoint 或逐行结果没有完整同步到仓库 |
| **实验包/参考实现** | 协议、代码或测试存在，不等于真实模型已经训练或正式评估 |

下文所有结论都按这个证据边界表述。服务器截图中的数字可以作为已报告结果，
但在原始工件同步前，不能写成“当前仓库已独立复算”。

历史部分覆盖与“视觉后果预测、历史/规则读取、规则到动作、开门到终点闭环”
直接相关的全部主实验和决定下一步的诊断。纯工程复刻、缓存/打包审计和同一实验的
交接副本不单列为新的科学成果。

---

## 4. 既有工作：短程视觉动力学与 latent 证据链

> 本文中以 `../../../` 开头的链接指向当前聚合工作区里的旁路证据；这些文件
> 不属于本实验线所在的嵌套 Git 仓库，新的 clone 不会自动包含。正式服务器
> 交接前应把必要结果报告同步为持久工件或登记稳定仓库 URL，不能把本机链接
> 当作本实验线已经交付的证据。

### 4.1 J2a–J2h：动作、状态、历史与两步 latent 中介

完整汇总见 [J2 全阶段结果](../../../J2_FINAL_RESULTS.zh.md)，最终统一实验见
[J2h 结果](../../../switchdoor_j2h_unified_mediated_composition_v1/FINAL_RESULTS.zh.md)。
这一系列不是直接做游戏通关，而是逐步回答冻结 V-JEPA latent 能不能支持
“历史 + 当前状态 + 动作 -> 下一状态”的受控预测。

| 阶段 | 问题 | 结果与作用 | 证据 |
|---|---|---|---|
| J2a | predictor 是否读取动作和隐藏规则历史 | action-effect R² 0.797；两步规则 R² 0.718；规则检索 97.36% | 可复算结果 |
| J2b | 同一当前状态下能否区分四个 MOVE | centered R² 0.792；nearest 97.98%；动作坍缩控制回到 0 | 可复算结果 |
| J2c | 是否只是记住位置模板 | open/closed R² -0.095，发现旧模型没有真正读取门状态 | 可复算负结果 |
| J2d | 平衡状态训练能否修复 current-state 使用 | open/closed 0.780；floor/wall 0.862；但旧规则能力明显遗忘 | 可复算结果 |
| J2e/J2f-0 | 两步组合为什么失败 | dev 组合几乎失败；换回规则专家后恢复，说明接口不是绝对不可用 | 可复算诊断 |
| J2f | 一个 checkpoint 能否同时保留规则和状态能力 | 两步规则 0.729；门状态 0.764；floor/wall 0.850 | 可复算结果 |
| J2g | 两个冻结模块能否通过 predicted `Q1hat` 串联 | Repair 0.514、Parent 0.501，配对增益很小 | 可复算结果 |
| J2h | 同一个 checkpoint 能否完成 history-on 第一步与 history-off 第二步 | RR R² 0.4981，95% CI [0.4763, 0.5180]；PP 0.0079；strict assignment 约 69.6% | 可复算结果 |

J2 最重要的正结论是：短程 predicted latent 确实携带后续一步可用的状态与
规则相关信息。最重要的限制是：能力在规则/初始状态 strata 间极不均匀，
最弱 stratum 只有约 0.060；这不是长程 rollout、规划或通用世界模型。

### 4.2 J3 与 pre-LLM：从 latent 证据到固定规则表示

- [J3 可执行规则桥结果](../../../switchdoor_j3_executable_rule_bridge_v1/FINAL_RESULTS.zh.md)
  在固定四规则 DSL 上得到 86.96% rule exact，95% CI [82.83%, 90.78%]。
  donor 控制表明输出会跟随历史中的规则证据。
- 但 J3 的 global DSL codebook 只有约 47%–51%。这意味着局部/root-matched
  读出可以很强，latent 却没有形成一个跨布局稳定的全局规则坐标。
- [pre-LLM evidence bridge](../../../switchdoor_prellm_evidence_bridge_v1/README.zh.md)
  在 fresh 上的 `predicted_query` 完整四规则精确率为 490/512 = 95.70%，
  历史遮蔽后只有 101/512 = 19.73%。它证明固定证据桥保留了规则信息，
  但仍是封闭四规则任务，不是开放规则归纳。

这条线给新主线留下的资产是：规则信息可以从受控 history/predicted latent 中
提取，并转成小型 DSL。它没有解决：如何从 agent 自己探索出来的开放历史中
形成规则、如何处理候选集以外的机制，以及如何用规则进行多步规划。

---

## 5. 既有工作：LLM/规则接口探索

### 5.1 J4/J5：结构化证据可以被语言模型消费

[J4C/J5A 交接](../switchdoor_j5a_fresh_rule_to_action_v1/README.zh.md)记录的
服务器报告为：结构化 observed evidence 227/256 = 88.67%，structured
predicted evidence 211/256 = 82.42%；两者差值区间跨 0。它支持“LLM 能消费
结构化规则证据”，但不能证明 observed 一定优于 predicted，也不是直接把
V-JEPA latent soft token 输入 LLM。

J5A/J5B 进一步把结构化规则接到动作相关判断，但当前仓库中的权威原始服务器
报告并不完整。[J5B closeout request](../switchdoor_j5b_matched_predicted_rule_v1/SERVER_CLOSEOUT_REQUEST.zh.md)
记录的人工转述主结果为
`predicted - observed = -0.04296875`，95% CI
`[-0.0859375, -0.0078125]`；这只能标为“服务器人工转述、尚未由原始 report
绑定”，不是当前仓库可复算结果。J5A/J5B 应被视为接口证据，而不是已完成的
在线规划器。

另一条直接 RGB 路径的
[Qwen3.5 RGB v3 报告](../../../qwen3_5_2b_switchdoor_rgb_lora_v1/reports/stage1.md)
落入 `MODEL_NEGATIVE_RESULT`：G3 perception gate 未过。这是一个有效负结果，
说明当时的原生 RGB history recipe 没有先建立可靠感知；它不能被扩大解释为
“RGB/VLM 永远不行”或“JEPA 已被证明必要”。该 run 为 `PARTIAL/INVALID`，
正式 Stage A/G5/Stage B/final 未执行，所以也不是完整 final 结论。

### 5.2 J6–J8：有参考实现，不应写成已资格化能力

- [J6 direct observed latent](../switchdoor_j6_direct_observed_latent_sft_v1/README.zh.md)
  与 J6.1、J6.2、J6.4–J6.8 方法包实现了 latent-to-soft-token、长历史、对齐、
  重构、蒸馏、locality 等候选接口；J6.3 仅存在于历史分支，不把它写成当前
  checkout 的已交付目录。
- [J6 方法套件](../switchdoor_j6_method_suite_v1/README.zh.md)提供可交给服务器适配的
  比较框架，但“包可运行”不等于任何 direct-latent reader 已经训练合格。
- J7 predicted-latent insertion 与 J8 short-horizon policy SFT 也是接口/实验包；
  当前没有足够本地绑定的 fresh 服务器结果，不能作为本主线的已通过上游。

基于这条线，新设计将检验一个尚未被证明的假设：LLM 是否适合作为候选规则的
提出器/编译器。无论结果如何，它都不同时承担真值判断、belief 更新和每一步
动作决策，否则失败后无法区分读取、验证和规划问题。

---

## 6. 既有工作：真正的开门与到终点闭环

### 6.1 V1：闭环控制本身是可行的

[V1 协议](../switchdoor_action_jepa_v1/EXPERIMENT_PROTOCOL.zh.md)使用固定规则、
一个按钮、一个门和可见目标。服务器报告显示：Action-JEPA+Value 成功率
0.607、开门率 0.904；Direct-Q 成功率 0；oracle-next 成功率 0.784。

它证明了“看图 -> 预测动作后果 -> 估值 -> 执行动作 -> 开门并到终点”的
闭环可以工作。但 V1 的参数量、融合方式与 Direct-Q 不匹配，且使用很强的
oracle remaining-distance 监督，不能据此声称 JEPA 结构普遍优越。

### 6.2 V2：JEPA 的优势依赖监督与信用传播条件

[V2 协议](../switchdoor_action_jepa_v2/EXPERIMENT_PROTOCOL.zh.md)用 2×2 设计分开
“预测结构 J vs 参数匹配 Q”和“oracle distance O vs terminal-WIN-only T”。
服务器报告：JO 0.4203、QO 0.4508、JT 0.3578、QT 0.0227；JT−QT 为
+0.3352，95% CI [0.2992, 0.3727]，但 JO−QO 区间跨 0。

结论是：在 terminal-only 离线信用传播中，预测因子化能防止 Direct-Q 崩塌；
在 oracle 监督下 J/Q 基本打平。因此不能说 JEPA 一般性胜出，而且 predictor
到 Value/闭环动作排序仍有巨大差距。

### 6.3 V3/V3.1：有历史，不等于读懂历史内容

- [V3](../switchdoor_action_jepa_v3_history_goal/EXPERIMENT_PROTOCOL.zh.md)加入三关、
  两个目标和跨关持久的隐藏正确颜色。L2 carry/reset 都约 0.4359，opposite
  flip 为 0；126/128 roots 的轨迹完全相同。模型实际上忽略了 history。
- [V3.1](../switchdoor_action_jepa_v3_1_paired_history/EXPERIMENT_PROTOCOL.zh.md)
  将同一 query state 与相反成功历史配对。A1 correct-reset 有 +0.0484，
  但 directional flip 只有 0.0453；A2 spatial evidence memory 的 flip 为
  0.1594，仍远低于 0.5。配对让历史开始影响分数，但没有让模型正确路由
  绿色/蓝色内容。

这些负结果非常重要：平均效率增益不能替代方向性因果翻转；如果相反历史没有
让后续路线稳定反转，就不能说 agent 读懂了规则。

### 6.4 V3.2–V3.3：目标位读取与窄闭环终于被拆开修复

- [V3.2 belief bottleneck](../switchdoor_action_jepa_v3_2_belief_bottleneck/README.zh.md)
  仍是负结果；learned、uniform、opposite 与 donor 难以区分，oracle 有空间。
- V3.2.1 对 T7 reader 做配对资格实验。服务器报告显示 fresh 分类与 twin-both
  都达到 1.0；但 learned/oracle downstream flip ceiling 只有约 0.2422，
  把下一瓶颈定位到下游 greedy controller。
- [V3.2.2 cycle-aware controller](../switchdoor_action_jepa_v3_2_2_cycle_aware_controller/EXPERIMENT_PROTOCOL.zh.md)
  不再训练模型，只替换为注册的非参数防循环 selector。服务器报告显示
  learned+pred efficiency 约 0.4677 -> 0.6910，learned/oracle flip 都约
  0.7430。
- [V3.3 revision 2](../switchdoor_action_jepa_v3_3_noisy_history/EXPERIMENT_PROTOCOL.zh.md)
  用真实 L1 事件 logits、History GRU、冻结 Predictor/Value 和 cycle-aware
  controller 串成闭环。服务器报告为 128 fresh roots、5 seeds、38,400 episodes、
  最长 delay 24；correct efficiency 0.7069 约等于 oracle 0.7074，uniform
  0.5215、reset 0.3700、opposite 0.0407；correct-uniform +0.1854，
  direction flip 95% CI [0.7484, 0.8555]，5 次 LOSO 全过。

V3.3 是 V4 前最重要的已报告正结果。它支持：在受控 SwitchDoor 合同内，
离线监督的小 GRU 能从 target-blind 的真实历史中抽取并保持一个目标颜色位，
跨过噪声与延迟，在 fresh L2 中驱动接近 oracle 的路线选择。

它没有证明：agent 自己决定 L1 探测顺序、在线发现未知规则、query 内实时更新
belief、学习搜索策略、开放机制归纳或 ARC-AGI-3 通用能力。L1 的探测顺序仍是
事前脚本，目标空间也只有绿/蓝二选一。

> 证据说明：V1–V3.3 的服务器数值目前主要来自用户保存的服务器报告截图；
> 协议、代码和 Git 提交可在仓库核对，但完整 raw JSON/checkpoint 尚未统一同步，
> 所以这里标为“服务器报告结果”，而不是“本地独立复算”。

---

## 7. 不作为新主线起点的分支

### 7.1 V4

[V4 MetaExplorer](../switchdoor_action_jepa_v4_metaexploration/README.zh.md)的实验包、
本地工程审查与一次全规模符号生成验证曾报告通过，但版本化结果工件未随包保存；
当前也没有本地绑定的正式五 seed 服务器训练结果。它尝试学习 amortized
meta-exploration，并不能替代真实的在线
“假设 -> 实验动作 -> 观察 -> 更新”闭环。本主线暂不依赖 V4。

### 7.2 R1/R1D

[R1 oracle rule context Adapter](../switchdoor_r1_oracle_rule_context_adapter_v1/README.zh.md)
尝试把四维 oracle rule code 通过 4,384 参数 Adapter 注入冻结 Predictor。
服务器报告的 mapping S=0.7800、J=0.5683；response S=0.5371、J=0.0742；
neutral pair=0.7567，effect readout 失败，最终为 `no_reliable_rule_signal`。

[R1D 小样本诊断](../switchdoor_r1_smalltrain_collision_diagnostic_v1/README.zh.md)
进一步显示：共有 393,216 条 public-input observations、319,488 个 unique
effective keys、24,576 个同输入同 target 的一致重复组（98,304 member rows），
exact contradictory collision 为 0；但 16-root 与 32-root 面板在每 root
2,048 次曝光下仍然 0/30 run pass。mapping 有部分信号，response 接近单向
塌缩，neutral gate 训练后立即失守，loss 平台约 1.10。

因此，当前“共享四规则 code -> 一个全局 128D context offset -> 冻结 Predictor”
的 dynamics 注入没有资格化，不能作为 rule-to-plan 的可靠上游。R1 没有注册
安全的 narrow planner，functional 固定为 indeterminate，所以它并没有正式测试
planner 本身。新主线不再把主要资源放在修这个 Adapter，而改用可执行规则与
显式 planner 先隔离模块 2。

---

## 8. 到今天为止，我们真正知道了什么

### 已经有证据支持

1. **开门与到终点的闭环不是从零开始。** V1/V2 已证明视觉后果预测、Value
   与控制器能在受控任务上形成部分闭环。
2. **短程 latent 包含动作、状态和部分规则信息。** J2 系列用 donor、state
   swap 和 action replacement 排除了多个捷径解释。
3. **固定四规则可以从 history/predicted evidence 中被读出。** J3/pre-LLM
   在封闭 DSL 上得到较强 fresh 结果。
4. **一个目标位可以在噪声历史中被保留并用于后续路线选择。** V3.3 rev2
   是当前最接近“经验影响后续行动”的合格里程碑。
5. **防循环和动作选择本身是独立瓶颈。** V3.2.2 说明 reader 变好之后，
   greedy controller 仍可能毁掉闭环。

### 仍然没有证据支持

1. agent 会在完全无规则提示时自己设计探索；
2. agent 会从真实交互中在线发现目标和动力学；
3. LLM 能从自生成开放历史中稳定读出新机制；
4. 自然语言规则会被下游动作网络真实使用；
5. 当前 JEPA predictor 能可靠做多步、跨机制 counterfactual planning；
6. 系统能处理候选规则集合之外的新对象、新动作语义或隐藏状态；
7. 任何现有结果构成 ARC-AGI-3 通关或通用智能证据。

### 当前最关键的路线调整

> 从“先训练一个 reader，再想办法把文本塞回动作网络”，调整为
> “先建立可验证 belief 与可执行 planner；LLM 只负责扩展候选规则空间”。

### 旧资产在新主线中的复用边界

| 旧资产 | 可以复用 | 不能继承的结论 |
|---|---|---|
| V3.2.2 | cycle-aware 低层 selector 与防循环逻辑 | 不代表一般多步 planner 已合格 |
| V3.3 | SwitchDoor engine、twins、事件历史、T7/GRU 正控 | 不代表主动探索或开放规则发现 |
| J3 | C0–C3 DSL、解释器、行为等价与 rule twins | 不代表开放程序合成 |
| pre-LLM | public/private 隔离、history-mask、固定 scorer | 不代表 LLM reader 已合格 |
| V4 | 经重新审计后可借用真实事件循环、exact teacher、动作预算代码 | 不继承 MetaExplorer 结果或 motif prior |
| R1/R1D | 作为“全局 rule vector 注入失败”的负证据 | 不继续用作默认 rule-to-plan 接口 |

---

## 9. 新主线的运行时架构

### 9.1 事实账本，而不是原始历史堆叠

每一次真实交互都先形成结构化事件：

```text
ObservedEvent = {
  pre_state_objects,
  action,
  post_state_objects,
  changed_objects,
  status,               # CONTINUE / WIN / GAME_OVER / ...
  available_actions,
  confidence,
  frame_references
}
```

RGB 和 JEPA latent 仍保留作证据，但 planner 与 verifier 优先消费事实账本，
避免让 LLM 在数百帧原始历史中同时做跟踪、因果推断和规划。

### 9.2 类型化规则 belief

规则不保存成一段不可执行的自然语言，而保存为候选程序：

```text
RuleHypothesis = {
  ontology,             # 哪些对象/属性存在
  dynamics,             # action + state -> next state
  goal,                 # 哪种状态算成功/失败
  hidden_state,         # 是否有跨步/跨关记忆变量
  preconditions,
  effects,
  confidence_weight,
  supporting_events,
  contradicting_events,
  unknown_mass
}
```

LLM 可以提出和编译候选；初始先验可以来自冻结训练或既往任务经验，但当前任务
内 posterior 的证据更新只能依据已经真实发生的事件及 verifier/似然。模拟后继
不能被当成观察证据，LLM 自报的“90% 确信”也不能直接当 posterior。

### 9.3 规则如何进入规划

planner 不能先把不同规则下的转移平均成一个 latent，再选动作。它必须：

1. 在每条候选规则 `h` 下分别模拟候选动作/短计划；
2. 分别计算任务进展、成功概率、风险和后续可恢复性；
3. 汇总 belief 加权的利用价值；
4. 计算动作结果对规则 belief 的预期区分度；
5. 只执行计划中的第一步真实动作；
6. 得到真实观察后重新验证和规划。

高置信、确定性规则可使用符号图搜索；多假设情形使用 belief tree、POMCP/BAMCP
风格的近似搜索。JEPA 的角色是视觉 grounding、局部可行性和短程候选后果，
而不是规则真值来源或整个长程 planner。

### 9.4 没有规则信息时怎样选探索动作

不存在脱离先验和代价的“绝对最优第一步”。如果两个动作在所有已知方面完全
对称，任意固定或随机 tie-break 都合理。通常的选择原则是：

```text
U(plan)
  = 预期通关进展
  + beta_goal * 目标假设的信息价值
  + beta_dyn  * 动力学假设的信息价值
  - lambda    * 真实动作数
  - rho       * 死亡/重置/不可逆风险
  - mu        * 重复状态和已知无效动作
```

开局策略按三层处理：

1. 若连控制语义都未知，先做短、可逆的校准动作；
2. 若移动已知，优先接近按钮、门、罕见对象或结构瓶颈，而不是随机游走；
3. 若多个目标候选，选择“到第一个候选的代价 + 猜错后转向下一候选的代价”
   最小的访问顺序。

探索不是最大化所有 novelty。只应奖励会改变通关计划的信息；当剩余假设虽然
不同却推荐相同动作时，不必继续花真实动作区分它们。

---

## 10. 阶段总览与依赖关系

```text
Stage 0 共同事件账本、typed DSL、verifier、planner trace
   |
Stage 1 已知动力学下的主动目标发现
   |
Stage 2 oracle 可执行规则真正改变多步计划
   |
Stage 3 封闭候选集内的主动机制辨识
   |
Stage 4 从真实事件历史读取并维护规则 belief
   |
Stage 5 读规则 + 主动探索 + 规划的在线闭环
   |
Stage 6 视觉 grounding 与 JEPA 的独立增量
   |
Stage 7A unknown/OOD 检测
   |
Stage 7B typed candidate/DSL 扩展
   |
Stage 7C holdout mechanism 闭环
   |
Stage 8 ARC-AGI-3 public 开发诊断
   |
Stage 9 冻结后的 semi-private/private/competition 评估
```

每个阶段都必须把事前约定的主要条件、对照和评估跑完。性能差是结果，不是
提前取消其他 arm 或替换 seed 的理由。只有数据泄漏、错误分母、错误身份、
接口语义不一致、非有限计算或无法恢复的执行故障才使该运行无效。

---

## 11. Stage 0：共同基础设施与正控

### 唯一问题

在不训练 reader 的情况下，事实账本、类型化规则、verifier、逐规则模拟和
单步执行/重规划的数据流是否自洽、可回放、不会看到 gold？

### 实现范围

- `ObservedEvent` 与对象身份跟踪；
- 分开的 `goal_belief`、`dynamics_belief`、`ontology_belief`、
  `hidden_state_belief`；
- typed DSL/interpreter；
- 按真实 transition 更新权重的 verifier；
- 只接收 public planner request 的 planner；
- 每一步保存候选规则、候选计划、分项效用、真实动作和 belief 更新；
- exact symbolic engine 下的 oracle replay。

### 关键对照

- 正确 oracle rule；
- shuffled rule；
- uniform belief；
- 隐藏 gold 字段泄漏测试；
- 同画面、不同规则 twin；
- deterministic replay 与一步一重规划。

### 完成含义

Stage 0 通过只说明基础设施能诚实地产生下一阶段的 go/no-go 证据；不说明任何
模型会读规则或会玩 ARC-AGI-3。

---

## 12. Stage 1：已知动力学下的主动目标发现

这是新主线应首先实现的实验。它复用 V3.3 的 SwitchDoor 世界，但删掉脚本化
的 L1 目标访问顺序。

### 12.1 Stage 1A：只测探索 planner

#### 唯一问题

当门、按钮、移动语义都已知，唯一未知量是“绿/蓝哪个目标算成功”时，agent
能否自己选择低成本的探测顺序，并在得到 `WIN/CONTINUE` 后更新 belief、完成
L1，再将正确目标带到 fresh L2？

#### 固定项

- 同一注册 SwitchDoor 物理语义、factorized layout generator、动作集合和目标 twins；
- 动力学、对象 grounding 和 public state 先给 oracle；
- belief 更新先使用精确枚举，不使用 LLM；
- T7/HistoryGRU 不进入 Stage 1A；本次正式包只使用 exact public-state symbolic router，
  视觉部署诊断留到逻辑闭环资格化之后另行注册；
- 所有 arms 共用冻结的 exact public-state symbolic router；
- 所有条件具有相同的候选动作、搜索预算和真实动作上限；
- planner 每次只提交一个真实动作，然后依据真实反馈重规划。

#### 完整条件

| 条件 | 作用 |
|---|---|
| `oracle_target` | 已知正确颜色的动作下界/可解性正控 |
| `scripted_v33` | 现有 V3.3 固定探测顺序基线 |
| `random_legal_cycle_safe` | 合法随机探索基线 |
| `nearest_first` | 始终先试当前路径最近的候选目标 |
| `progress_only` | 与主条件共享候选、动力学、控制器和预算，但在第一次目标反馈处截断，不计算反馈后的恢复路线 |
| `novelty_only` | 只追求 candidate macro 中未访问的公共状态，诊断 novelty trap |
| `active_goal_main` | 最小化 exact belief 下包含错误首探恢复分支的完整期望动作代价 |

所有条件都必须在当前 Stage 1 runner 与同一 roots 上并发重跑；`scripted_v33`
表示复现固定探测策略，不得直接拿历史 V3.3 截图数字当本轮基线。

#### 设计与统计单位

- 同一个 root 的绿/蓝目标 twin 与全部条件配对；
- 以生成目标干预前的基础布局 identity/dyad 为独立单位；颜色 twin、arm 和
  environment/planner 随机重复都嵌套其中；
- 按 D4、拓扑、两个目标路径不对称程度、按钮位置分层/区组；
- 事前固定随机化 seed 和执行顺序，避免环境时间漂移与 arm 顺序混淆；
- fresh confirmation 在 planner、utility 和阈值冻结后生成。

#### 主要指标

- L1 与 L2 是否完成；
- 总真实动作数与相对 oracle 的 excess actions；
- 获得第一条决定性反馈所需动作；
- 相对 oracle 最短路径的动作效率；本阶段没有人类基线，不使用正式 RHAE 名称；
- belief 更新后路线是否按目标 twin 正确翻转；
- 重复状态、no-op、invalid、reset 和不可逆失败；
- 反馈后的 contingent recovery value 是否真正改变首探计划。

#### 结果分叉

- `oracle_target` 失败：先修状态表示、局部控制或 macro，不讨论主动探索；
- `active_goal + oracle dynamics` 失败：问题在效用、搜索深度或计划表示；
- Core 中 active 与 exact teacher 非劣且 L2 carry 控制方向正确：低遗憾闭环接口成立；
- prior-conditioned 面板中 active 优于注册的 progress heuristic，且 teacher/headroom/
  paired-prior route flip 正控成立：只支持注册条件分布内的 Bayes-risk goal ordering；
- novelty 高但完成差：发生 novelty trap；
- 完成率高但动作很多：风险/信息权重或搜索视野需要另注册诊断。

如果事前重放显示 `nearest_first` 在整个注册分布上已经等于 Bayes 最优，Stage 1A
只能证明低 regret 的闭环正确性，不能包装成复杂信息价值优于简单启发式。需要
检验非平凡 VOI 时，应另注册带明确决策分歧的任务，而不是看完结果后临时加题。

### 12.2 Stage 1B：把精确 belief 换成已有历史 reader

只有在 1A 完成后才做两步：

1. `1B-replay`：冻结 Stage 1A explorer、轨迹前缀、oracle dynamics、grounding、
   planner、controller 和所有下游，只把 exact belief 换成 T7+HistoryGRU；
2. `1B-live`：reader 冻结后再进入实时自生成轨迹，单独测分布迁移。

reader 只能在 train/dev roots 训练和适配；confirmation 前冻结。保留 exact
belief 作为同轨迹正控，不能让 reader 同时改变数据采集 policy。

这样可区分：

- planner 会探索，但 reader 读不懂自生成历史；
- replay 正确但 live 失败，说明存在自生成轨迹分布迁移；
- 或两者都正常。

Stage 1B 仍使用 oracle dynamics/public state，只处理绿/蓝二元目标，不声称
开放规则阅读，也不在这一阶段归因 Predictor/Value。

---

## 13. Stage 2：oracle 可执行规则如何真正进入规划

### 唯一问题

在 reader 完全不参与、规则由 oracle typed DSL 提供时，planner 能否因为规则
不同而产生正确的多步路线翻转？

### 任务扩展

构造双按钮、双门、同画面异规则 twins。候选规则至少分别改变：

- 哪个按钮控制哪扇门（mapping）；
- 交互使门打开、关闭还是 toggle（response）；
- 哪条按钮 -> 门 -> 目标路线可行；
- 必要时加入会使贪心最短路失败的延迟后果。

同一个当前画面、对象位置、候选动作和目标保持不变，只切换可执行规则。
进入主资格面板的 root 必须事前证明至少有一个可达决策点会因规则不同而改变
最优动作；规则虽然不同但最优计划完全相同的 root 只进入描述面板。

### 条件

| 条件 | 说明 |
|---|---|
| `true_engine_oracle` | 直接用真实环境转移的规划上界 |
| `executable_correct` | 输入正确 typed rule 的主条件 |
| `executable_shuffled` | 输入配对错误规则的因果负对照 |
| `uniform_rule_belief` | 不知道规则的 belief 基线 |
| `score_only_v33` | 现有目标 Value/cycle-aware 路线基线 |

### 主要判据

- 相反规则 twin 是否让首个关键动作与完整计划方向性翻转；
- correct rule 是否优于 shuffled/uniform，而不是只提高平均分；
- 在同预算下的完成率、真实动作数、无效交互和回退次数；
- oracle engine 有 headroom 时，typed rule planner 是否接近它；
- planner trace 能否从规则、前置条件、模拟后果重放。

如果正确 oracle rule 都不能稳定改变计划，不能继续把 LLM reader 接进来。
那时应修的是 DSL expressivity、搜索、macro 或 JEPA 局部后果，而不是读规则。
Stage 2 的正式面板只使用同一 exact public state 与 symbolic executor；
`symbolic-only vs hybrid JEPA` 全部留到 Stage 6，避免重复改变表示。

---

## 14. Stage 3：封闭候选集内的主动机制辨识

### 唯一问题

当真实规则未知、但完整有限候选库确定包含真规则时，planner 能否主动选择会
区分行为规则的真实动作，用 observation 更新 posterior，并用更少动作通关？

这一阶段仍不使用 LLM。它把“提出候选规则”暂时替换为精确枚举，从而只检验
belief update、信息价值和多假设规划。

### 任务与候选集

先使用 J3 的 C0–C3：

```text
switch_mapping in {same_color, cross_color}
door_response in {open_only, toggle}
```

目标先固定或已知。agent 知道四条候选程序，但不知道当前 root 的 rule ID。
观察上等价、会产生相同未来计划的字符串规则必须合并为一个 behavior class。

正式 root 必须在注册动作预算内可解，且至少存在一个可达交互，能区分两个会
导致不同后续计划的 behavior classes。这个 headroom filter 必须只依赖 symbolic
任务结构，在 confirmation 生成前冻结并报告排除数量，不能按模型结果筛 root。

### 条件

| 条件 | 作用 |
|---|---|
| `clairvoyant_rule_oracle` | 已知真规则的动作下界 |
| `exact_bayes_teacher` | 精确 belief-space 规划上界 |
| `belief_space_voi_main` | 计划相关信息价值 - 动作成本 - 风险 |
| `map_rule_only` | 始终按当前最高概率规则规划 |
| `progress_only` | 不为规则消歧付出动作 |
| `hypothesis_disagreement_only` | 只追 typed candidate 后果分歧，不引入 JEPA |
| `count_novelty` | 访问计数/新奇度基线 |
| `random_legal_cycle_safe` | 合法随机基线 |

### 信息隔离

- true rule ID 与 gold program 只在环境/scorer 侧；
- planner 只得到候选程序、当前权重、public state 和合法动作；
- verifier 只能使用已经真实发生的 transitions；
- JEPA/symbolic 模拟出来的 successor 不能写入事实账本或更新 posterior；
- 证据不足时必须保留多假设，不得强制收敛到单一规则。

### 独立单位与指标

独立单位是生成规则干预前的基础 mechanism-layout identity。同一 identity 的
四个 rule twins、多个 level、动作和 planner/environment repeats 都是嵌套
配对重复。主要指标为 completion-weighted action efficiency 与相对最强非
oracle baseline 的配对差；另报：

- 首次排除错误 behavior class 所需真实动作；
- held-out 下一真实 transition 的 Brier/log score；
- 每条证据前后的 candidate weights；
- belief 改变后计划是否方向性翻转；
- 冗余探针、循环、不可逆失败和 oracle-rule regret。

### 结果分叉

- teacher 无 headroom：任务不能评价主动机制发现；
- posterior 正确但计划不变：Stage 2 接口仍有问题；
- posterior 错误：event extraction、likelihood 或 verifier 有问题；
- exact Bayes 有效而近似 VOI 失败：搜索/utility 问题；
- VOI 与纯 disagreement 完全相同：当前任务没有检验“信息是否改变计划”。

阳性最多支持有限、包含真值候选库中的主动规则辨识；不支持 LLM 生成新规则。

---

## 15. Stage 4：从真实历史读取并维护规则 belief

### 唯一问题

在 Stage 2 的 planner 与 typed DSL 冻结后，reader 能否从 agent 真实经历的事件
历史中提出覆盖真规则的候选集，并让 verifier 根据后续观察收敛或保留 unknown？

### 15.1 主资格输入与轨迹冻结

Stage 4 的主资格实验只使用 oracle structured events，故意排除 perception 与
JEPA 误差。轨迹由冻结的 Stage 3 collection policy 在事前生成；同一个 root、
同一个截断时刻的完全相同历史前缀配对输入所有 reader 条件。

reader 只在 train/dev roots 训练和选择 prompt/recipe，confirmation 前冻结，
confirmation 中不得更新参数或改变前缀。RGB tracker、JEPA evidence、raw RGB
和 hybrid 输入全部移到 Stage 6；若提前运行，只能标为端到端描述诊断，不能
归因 reader。

### 15.2 输出合同

LLM 只能输出可解析的 typed candidates：对象类型、动作前置条件、状态变化、
目标/终止条件和可检查谓词。无法解析或与公共事实矛盾的候选由 verifier 拒绝，
但必须保留 `unknown` 质量，不能强迫四选一。

### 15.3 评估前缀

- `P0_no_evidence`：只有初始画面，正确行为应是保留不确定性；
- `P1_partial_evidence`：已有部分变化，但多条规则仍等价；
- `P2_sufficient_evidence`：已有足够区分信息；
- `catalog_out`：真实机制不在注册候选族中。

### 15.4 条件与控制

- deterministic version-space oracle；
- LLM typed top-k 主条件；
- LLM natural language -> parser；
- forced single hypothesis；
- history shuffle；
- key-event mask；
- matched irrelevant frames；
- catalog-out/OOD 机制。

### 15.5 指标

- gold rule 是否进入 top-k；
- P0/P1 的 premature-collapse rate；
- P2 exact 与 factor exact；
- 下一真实 transition 的 log loss/Brier/calibration；
- verifier violation 与反例后恢复；
- OOD abstention recall、false abstention；
- 规则复杂度、解析失败和候选增长成本。

Stage 4 的主结果是规则 belief 质量，不是游戏完成率。只有 reader 单独资格化后，
才允许接入已冻结的 Stage 2/3 planner。

### 15.6 闭集读取与开放提案分开

- Stage 4A 只让 LLM 在有限 behavior catalog 中输出 top-k，并与 exact enumerator
  比较；如果 enumerator 更好，就继续用 enumerator，不强行证明 LLM 有增量。
- Stage 4B 才把真规则移出模板枚举，但仍限制在已知 DSL primitives 的新组合；
  比较 forced closed catalog、unknown-aware no-synthesis、typed synthesis 与 oracle AST。
- 新对象类型或新 DSL primitive 不在 Stage 4B 声明范围内，留给 Stage 7A。

---

## 16. Stage 5：完整在线自主发现闭环

### 唯一问题

将 Stage 1/3 的主动探索、Stage 2 的 executable planner 与 Stage 4 的 reader
冻结接通后，agent 能否在没有规则提示的 fresh 任务中形成：

```text
探索 -> 提出假设 -> 真实验证 -> 更新 belief -> 规划 -> 通关
```

### 主要条件

- oracle joint belief；
- exact catalog enumerator；
- learned reader + verifier + active planner 主条件；
- no verifier；
- forced single hypothesis；
- no persistent rule memory；
- no information value；
- direct LLM action agent；
- shuffled evidence 与 opposite rule twins。

Stage 5 统一使用已经资格化并冻结的 structured/symbolic 路径；不在这里同时
更换 RGB/JEPA 表示。表征与短程预测增量由 Stage 6 单独比较。

### 主要指标

- 关卡/环境完成；
- Relative Human Action Efficiency 风格的真实动作效率；
- 第一次正确规则进入 top-k、成为主后验与真正改变路线所需动作；
- 矛盾出现后的恢复动作数；
- 假设切换次数、错误锁定时间和 unknown 使用；
- 每种失败落在 perception、reader、verifier、planner 或 controller 的哪一层；
- 内部搜索/LLM compute 与外部动作成本分别报告。

只有完整闭环结果能支持“agent 自己探索并利用经验通关”的受控结论。单独的
rule exact、latent MSE 或 planner oracle 正控都不能替代它。

---

## 17. Stage 6：视觉 grounding 与 JEPA 的独立增量

这一阶段故意放在逻辑闭环成立之后，避免视觉误差与规则/规划错误混在一起。

### 17.1 视觉事实构造

固定 reader、verifier 和 planner，比较：

- oracle symbolic public state；
- raw RGB/object decoder；
- generic self-supervised features；
- frozen spatial JEPA；
- shuffled/cross-root/zero feature controls。

主问题是 RGB/JEPA 生成的事实账本能否替代 oracle public state。报告 future
transition、规则恢复和闭环效率相对 oracle-state 的损失。JEPA 若与 raw RGB
相当，就不能声称 JEPA 必要。正式比较必须匹配 decoder 结构、训练数据、参数/
计算预算；无法匹配时只能声称整个接口 recipe 不同，不能归因表征本身。

### 17.2 JEPA 短程后继进入规划

在事实账本已经合格时，比较：

- executable rule only；
- rule + JEPA hybrid；
- hybrid + predictor masked/shuffled；
- JEPA predictor only（缺规则的描述诊断，不进主 contrast）；
- RealNext 仅作定位上界。

主要因果对比只有 `rule-only` 与 `rule+JEPA hybrid`：两者的规则输入、planner、
候选动作、真实动作预算和其他组件完全相同。`JEPA predictor only` 因缺少规则，
只作描述诊断。完整报告内部搜索/模型成本；若 RealNext 有效而 predicted 无效，
定位到 predictor 接口；若 hybrid 与 rule-only 相同，不能声称 JEPA 带来规划
增量。RealNext 只能离线定位 headroom，不能被正式 planner 使用，也不能更新
当前任务 belief。

---

## 18. Stage 7A：unknown/OOD 检测

### 唯一问题

系统能否承认“现有规则语言不够”，而不是把未知机制错误压进已知四规则？

按完整 mechanism family holdout，而不是只 holdout 布局；分别加入未见对象关系、
动作语义、延迟效果、资源变量和跨关隐藏状态。机制、目标、ontology 与
perception uncertainty 分开报告。

Stage 7A 只测 OOD/unknown detection、false known absorption、false abstention
和校准，不同时评价规则扩展或通关。对照为 closed-world forced choice、
unknown-aware no-synthesis 与 oracle OOD label。

---

## 19. Stage 7B：typed candidate/DSL 扩展

Stage 7B 的主资格对完整注册 OOD panel 使用 oracle/fixed unknown trigger，再让
LLM 提出新的可执行 predicates、effects、goal/terminal 或已知 primitives 的
组合，并同时提出最小判别实验。这样 proposal 能力不按 learned detector 成功
与否挑选容易样本。learned-trigger 版本只作次要诊断；真正端到端组合留给
Stage 7C。候选必须先通过 parser/interpreter、行为等价合并和真实 transition
验证，才能进入 planner。

对照包括 forced closed catalog、unknown-aware no-synthesis、typed synthesis、
natural-language-only、verifier-less confidence 与 oracle expanded DSL。主要指标
为 holdout behavior coverage、程序有效率、最少判别动作和错误规则吸收；不在
这一阶段同时测完整闭环通关。

---

## 20. Stage 7C：holdout mechanism 闭环

冻结 Stage 7A/7B 后，在完整未见 mechanism families 上运行主动探索、规则扩展、
验证与规划闭环，测完成、动作效率、恢复和失败归因。该阶段通过只证明在注册的
合成 holdout families 上可以扩展，不等于任意程序归纳。

---

## 21. Stage 8/9：ARC-AGI-3 评估与交付

### Stage 8：public 开发诊断

public environments 只用于 API/动作空间适配、错误类型和冻结系统的一次
development readout。所有 game-specific patch 必须记录；反复针对 public games
调参后的最好成绩不能作为机制泛化证据。

### Stage 9：冻结评估

- 在最终评估前冻结 reader、DSL、verifier、planner、预算和超参数；
- semi-private/private 或 competition mode 不用于再选择方案；
- competition mode 的 one-`make`、不可 game reset、动作集合变化等约束进入
  runner，而不是事后人工修正；
- 每步保存观察、可用动作、候选规则、belief、候选计划、选择理由和环境响应。

最终报告 completion 与官方 RHAE、每关真实动作、探索/执行动作分解、内部
LLM/搜索成本和失败恢复；public、semi-private、private 分开。与 random、
reactive VLM、coding-agent、无 JEPA、无 LLM、无 verifier 等匹配 baseline 比较，
不用 public leaderboard 的单一涨分反向改写机制结论。

Stage 9 才回答外部 benchmark 表现；前面的阶段只回答构件是否按预期工作。

---

## 22. 所有阶段共同的实验设计规则

### 22.1 独立单位与配对

- 以环境 root/game family 为独立单位；
- 目标 twin、规则 twin 和各 arm 在同一 root 内配对；
- environment/planner 随机 seed 与训练 checkpoint seed 分开：前者是同一 unit
  内的运行重复，后者是 recipe 稳健性重复；两者都不能直接扩大独立样本量；
- 先在每个基础 layout/mechanism identity 内聚合，再对这些基础 units 重采样；
  另报每个训练 seed 的 root-first 效果，不把 probe/lineage/seed 伪装成 n；
- 对方向性干预报告 joint/flip，不能只看平均 success。

### 22.2 分层与随机化

- 按 D4、拓扑、路径长度不对称、对象布局和机制族区组；
- 事前固定数据 split、随机化 seed 和 arm 执行顺序；
- train/dev/confirmation 按 root 与视觉 orbit 隔离；
- 不按模型分数、latent 距离或运行结果挑 root。

### 22.3 结果与停止规则

- 每个阶段完整跑完事前约定的 baseline、ablation 和 evaluation；
- 性能差、某个 seed 失败或中间曲线不好都不是换 seed、延长预算或取消对照的理由；
- 只有实验有效性问题可以停止并修复；
- 负结果必须保存固定分母和失败行；
- 下一阶段是否“集成”可以有事前资格规则，但不等于当前阶段实验可以不跑完。
- 性能资格只限制下游集成，不自动取消后续独立诊断，也不把低性能运行变无效。

### 22.4 结论边界

- oracle 条件只证明下游可用，不是 learned 模型成果；
- real-next/真实引擎正控只定位 headroom；
- 结构化事实优于 RGB 不自动证明 JEPA 必要；
- LLM 规则文本正确不自动证明 planner 使用了规则；
- SwitchDoor 成功不自动外推 ARC-AGI-3；
- public ARC 分数不自动证明私有机制泛化。

### 22.5 每个子协议必须冻结的统计决策

本总纲不注册具体阈值。每个阶段的机器 config 必须在运行前明确一个主要
estimand、一个主要 contrast、固定分母、样本/精度依据和完整结果解释矩阵；
“更好”“接近”“稳定”“合格”都不能在看过结果后临时定义。其余指标标为
secondary/diagnostic，并完整报告但不得替代主问题。

---

## 23. 每次服务器交接必须保存的最小工件

不为形式而堆 manifest；只保存能解决明确风险的证据：

- 唯一科学 config 与 Git commit；
- split/root/orbit 身份和选择方法；
- 冻结上游模型/reader/planner 的必要 receipt；
- 每个真实动作前后的原始观察与结构化 event；
- 每步 top-k hypotheses、权重、支持/反对证据；
- 每条候选计划的分项 utility 与最终动作；
- 固定分母的逐 root 原始结果；
- root-first 汇总、bootstrap/敏感性和状态映射；
- 实际 Python/PyTorch/CUDA/device 与工程适配；
- `engineering_adaptations` 与 `protocol_deviations`；科学协议偏离必须停止并另注册。

CUDA、依赖、路径、缓存、GPU 拓扑、microbatch 和兼容 API 可由服务器 Agent
适配并记录；研究问题、对照、split、信息可见范围、指标、分母与声明边界不可
因环境方便而改变。

---

## 24. 当前立即执行的下一步

第一份正式子实验已经注册为：

```text
stage_01_active_goal_discovery_v1/
```

其唯一子协议、机器配置、服务器交接和参考实现均位于该目录；本总纲不重复子协议
中的数值和资格阈值。

它只实现 Stage 0 的最小必需接口与 Stage 1A，不接 LLM，不放开未知动力学，
也不训练新的 JEPA。先回答一个干净问题：

> **在物理机制已知、目标绿/蓝未知时，agent 能否保持相对 exact teacher 的低遗憾，
> 并在注册的 prior-conditioned decision-disagreement 分布上比纯进展 heuristic 更少花费
> 真实动作，同时根据事实反馈更新 belief 并完成 L1/L2？**

这一步如果失败，继续做 LLM reader 只会增加混淆；如果通过，我们才有一个
真实可用的“信息不足时怎么行动”的骨架，再把 oracle dynamics 替换为 learned
预测，把 exact belief 替换为历史 reader，最后扩展到开放规则。

---

## 25. 建议目录结构

Stage 1A 子目录已经正式创建；其余子目录只在相应实验真正注册时再创建：

```text
arc_agi3_autonomous_discovery_program/
  README.zh.md
  stage_01_active_goal_discovery_v1/
  stage_02_executable_rule_planning_v1/
  stage_03_active_rule_discovery_closed_catalog_v1/
  stage_04_rule_belief_reader_v1/
  stage_05_online_discovery_loop_v1/
  stage_06_visual_jepa_increment_v1/
  stage_07a_unknown_ood_detection_v1/
  stage_07b_typed_dsl_expansion_v1/
  stage_07c_holdout_mechanism_loop_v1/
  stage_08_arc_public_diagnostic_v1/
  stage_09_arc_frozen_evaluation_v1/
```

---

## 26. 外部方法与官方资料

### ARC-AGI-3 官方资料

- [ARC-AGI-3 2026 competition](https://arcprize.org/competitions/2026/arc-agi-3)
- [ARC-AGI-3 technical report](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf)
- [Scoring methodology / RHAE](https://docs.arcprize.org/methodology)
- [Available actions](https://docs.arcprize.org/actions)
- [Competition mode](https://docs.arcprize.org/toolkit/competition_mode)
- [Human first-run replay dataset](https://arcprize.org/blog/arc-agi-3-human-dataset)

### 相关方法

- [Bayes-Adaptive POMDPs](https://proceedings.neurips.cc/paper/2007/hash/3b3dbaf68507998acd6a5a5254ab2d76-Abstract.html)
- [Plan2Explore](https://proceedings.mlr.press/v119/sekar20a.html)
- [MAX: model-based active exploration](https://proceedings.mlr.press/v97/shyam19a.html)
- [VIME](https://proceedings.neurips.cc/paper/2016/hash/abd815286ba1007abfbb8415b83ae2cf-Abstract.html)
- [Information-Directed Sampling](https://arxiv.org/abs/1403.5556)
- [Safe Exploration in MDPs](https://arxiv.org/abs/1205.4810)
- [Theory-Based Reinforcement Learning / EMPA](https://arxiv.org/abs/2107.12544)
- [WorldCoder](https://proceedings.neurips.cc/paper_files/paper/2024/hash/820c61a0cd419163ccbd2c33b268816e-Abstract-Conference.html)
- [V-JEPA 2](https://ai.meta.com/research/vjepa/)

这些工作只提供设计参照。具体实验是否成立，仍由本主线的配对干预、真实动作
闭环、fresh split 和可回放工件决定。
