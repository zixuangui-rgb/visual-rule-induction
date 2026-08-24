# ARC-AGI-3 自主发现与规划实验主线总纲

> 状态：新实验主线的项目总纲，尚未产生本主线的实验结果。
>
> 创建日期：2026-08-20。
>
> 阶段路线修订：2026-08-24。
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

因此，我们的核心目标不是“把整段历史交给 LLM，让它猜一句规则”，也不止是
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

所以本主线采用以下能力顺序：

```text
先建立利用历史反馈的探索与记忆骨架
  -> 尽早验证“图像 + 历史 + 已知规则 -> 动作”
  -> 在精确候选规则中学习主动消歧
  -> 让 LLM 从真实历史提出 typed rules
  -> 资格化“LLM 规则 -> Predictor/动作”的反作用接口
  -> 用多规则 belief 驱动想象、行动与真实反馈修正
  -> 最后形成自主发现闭环并进入未知机制与 ARC 评估
```

这一路线既不把所有模块一次性联合训练，也不假设 reader、Predictor 和动作模型
各自可用后便会自然接通。尤其是“规则读对”与“规则真正改变预测和动作”之间，
必须有独立的能力阶段。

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

> 从“LLM 读出一句规则就算完成”，调整为“先让 oracle typed rule 能稳定控制
> 预测与动作，再让 LLM 输出同一种可执行规则工件，最后由多规则 belief 和真实
> 反馈形成在线修正闭环”。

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

同一条 `RuleHypothesis` 需要同时具有两种下游表示：一份可由解释器和 verifier
执行的 typed artifact，以及一份由确定性 compiler 产生、可供 Predictor/动作模型
消费的规则条件。二者必须来自同一事实源，不能让自由文本、规则 ID 或另一个隐式
标签成为实际控制信号。

### 9.3 规则如何进入规划

planner 不能先把不同规则下的转移平均成一个 latent，再选动作。它必须：

1. 在每条候选规则 `h` 下分别让可执行引擎或规则条件 Predictor 模拟候选动作/短计划；
2. 分别计算任务进展、成功概率、风险和后续可恢复性；
3. 汇总 belief 加权的利用价值；
4. 计算动作结果对规则 belief 的预期区分度；
5. 只执行计划中的第一步真实动作；
6. 得到真实观察后重新验证和规划。

高置信、确定性规则可使用符号图搜索；多假设情形使用 belief-aware 的近似搜索。
JEPA 的角色是视觉 grounding 和规则条件下的短程候选后果；动作模型负责把这些
后果变成选择。规则是否正确仍由真实观察检验，不能由 Predictor 给自己的输出判真。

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

## 10. 新阶段规划：每个 Stage 要获得什么能力

本节只规定能力目标和前后关系，不提前冻结具体模型、数据规模、实验条件或资格阈值。
这些细节必须等相应 Stage 正式注册时写入独立协议。

事件账本、typed DSL、rule compiler、verifier、真实/预测信息隔离和可回放 trace
是所有阶段共用的基础，不再作为一个单独研究 Stage。整体能力顺序是：

```text
Stage 1  利用历史反馈
  -> Stage 2  给定规则后正确行动
  -> Stage 3  在多条规则间主动消歧
  -> Stage 4  LLM 从经历中提出规则
  -> Stage 5  LLM 规则真正控制预测与动作
  -> Stage 6  规则 belief 驱动想象、行动与在线修正
  -> Stage 7  完整自主发现闭环
  -> Stage 8  未知机制泛化与 ARC 外部检验
```

这些 Stage 描述的是科学能力，而不是必须串行等待的工程任务。没有共享科学依赖的
数据生成、接口开发和诊断可以并行；一个阶段的低性能也不使其他独立问题失去研究价值。

### Stage 1：让系统会利用历史反馈

目标是建立最基础的经验利用能力。系统在物理机制已知时，能够主动获得目标相关
反馈、保存已经确认的事实，并让这些事实改变后续行动，而不是反复尝试或忘记前面
发生过什么。

Stage 1 完成后，后续阶段拥有一个会探索、会记忆真实反馈、会依据新证据重规划的
基础骨架。现有 Stage 1A、Stage 1B-replay，以及后续检验自生成历史分布迁移的
Stage 1B-live 都属于这个目标；具体结论仍以各自冻结协议和真实结果为准。

### Stage 2：让系统在给定规则后正确行动

目标是尽早资格化最终动作接口的基本形态：

```text
当前图像 + 因果历史 + oracle typed rule -> 下一真实动作
```

系统不仅要收到规则，还要在规则改变时正确改变动作。这个阶段不要求模型自己发现
规则；它先回答一个更基础的问题：只要规则已经给对，视觉、历史、规则和动作之间的
接口是否真的可用。

Stage 2 完成后，后续阶段拥有一个可以消费明确规则的动作执行器，而不是等到完整
自主闭环时才第一次发现动作模型不会使用规则。

### Stage 3：让系统在多条候选规则之间主动消歧

目标是让系统在不知道哪条规则正确时保留多个候选，不急着猜一个答案。它需要根据
当前 belief 判断哪些真实动作既能推进任务，又能区分仍然可能成立的规则，并根据
真实后果更新判断。

这一阶段先使用已知、有限且包含真值的规则空间，集中解决“不确定时如何行动”。
Stage 3 完成后，系统具备从单规则执行器升级为 belief-aware 探索者的能力。

### Stage 4：让 LLM 从真实经历中提出规则

目标是让 LLM 读取真实观察、动作和反馈历史，输出 top-k 类型化、可执行、可证伪的
规则假设及其证据，而不是只生成一段听起来合理的自然语言解释。

Stage 4 完成后，系统拥有规则 proposer/reader。但“规则文字正确”仍不表示 Predictor
或动作模型真正使用了规则；这正是下一阶段必须单独解决的问题。

### Stage 5：让 LLM 规则真正控制预测与动作

这是整条研究路线的核心接口阶段。目标是把 LLM 输出的 typed rule 编译成下游模型
能够消费的控制条件，使规则不只停留在文本或日志中，而能真实改变：

```text
同一状态、同一候选动作下的预测后果
  -> 候选动作的排序与最终真实动作
```

这条能力应先在正确 oracle rule 下成立，再把规则来源替换为 LLM reader。若 oracle
rule 都不能控制下游，问题在 rule compiler、Predictor 或动作接口，不能归因给 LLM。

Stage 5 完成后，系统才拥有真正的“规则反作用链”：LLM typed rule 能改变 Predictor
给出的候选未来，并使这些变化进一步改变动作选择。直接使用规则的 action policy
可以作为并行路径，但不能替代这条主链的验证。

### Stage 6：让规则 belief 驱动想象、行动与在线修正

目标是把 Stage 5 的单条规则控制升级为多假设闭环。系统保留由 LLM 提出的多条规则
假设，并由 belief updater 根据真实反馈维护其权重；系统在每条规则下分别想象候选
动作后果，再综合任务进展、消歧价值、动作成本和风险选择一个真实动作。

互斥规则不能先被平均成一个不存在的“折中未来”。执行动作后，只有真实新观察可以
提高、降低或淘汰规则权重；预测结果不能给自己的规则作证。

Stage 6 完成后，系统能够从初始错误或不完整的规则判断中恢复，让 belief 的变化持续
改变后续预测、探索与计划。

### Stage 7：形成完整的自主发现闭环

目标是在不提供正确规则的 fresh 任务中，把前面的能力组成真正的在线系统：

```text
原始观察与真实历史
  -> LLM 提出规则
  -> 规则控制候选未来预测
  -> belief 与预测共同决定探索或通关动作
  -> 真实反馈验证规则
  -> 必要时修正规则或重新提案
  -> 完成任务
```

Stage 7 不再是第一次尝试解决 rule-to-Predictor 或 rule-to-action 接口，而是检验已经
资格化的模块能否在自生成历史和连续决策中共同工作。只有这一阶段的结果才可以在
受控范围内支持“自主探索、发现规则并利用规则通关”。

### Stage 8：面对未知机制并接受 ARC 外部检验

目标是检验系统能否超出训练时的固定规则表：识别现有规则空间无法解释的情况，
提出或接纳新的 typed 组合，在新对象、新视觉、新布局和新机制族中继续验证与行动。

完成受控的未知机制测试后，系统才进入 ARC-AGI-3 public diagnostic；所有选择冻结后，
再进行 private、semi-private 或 competition 评估。外部评估回答的是实际迁移能力，
不能由 SwitchDoor 内部成功提前代替。

---

## 11. 所有阶段共同的实验设计规则

### 11.1 独立单位与配对

- 以环境 root/game family 为独立单位；
- 目标 twin、规则 twin 和各 arm 在同一 root 内配对；
- environment/planner 随机 seed 与训练 checkpoint seed 分开：前者是同一 unit
  内的运行重复，后者是 recipe 稳健性重复；两者都不能直接扩大独立样本量；
- 先在每个基础 layout/mechanism identity 内聚合，再对这些基础 units 重采样；
  另报每个训练 seed 的 root-first 效果，不把 probe/lineage/seed 伪装成 n；
- 对方向性干预报告 joint/flip，不能只看平均 success。

### 11.2 分层与随机化

- 按 D4、拓扑、路径长度不对称、对象布局和机制族区组；
- 事前固定数据 split、随机化 seed 和 arm 执行顺序；
- train/dev/confirmation 按 root 与视觉 orbit 隔离；
- 不按模型分数、latent 距离或运行结果挑 root。

### 11.3 结果与停止规则

- 每个阶段完整跑完事前约定的 baseline、ablation 和 evaluation；
- 性能差、某个 seed 失败或中间曲线不好都不是换 seed、延长预算或取消对照的理由；
- 只有实验有效性问题可以停止并修复；
- 负结果必须保存固定分母和失败行；
- 下一阶段是否“集成”可以有事前资格规则，但不等于当前阶段实验可以不跑完。
- 性能资格只限制下游集成，不自动取消后续独立诊断，也不把低性能运行变无效。

### 11.4 结论边界

- oracle 条件只证明下游可用，不是 learned 模型成果；
- real-next/真实引擎正控只定位 headroom；
- 结构化事实优于 RGB 不自动证明 JEPA 必要；
- LLM 规则文本正确不自动证明 Predictor、planner 或动作模型使用了规则；
- SwitchDoor 成功不自动外推 ARC-AGI-3；
- public ARC 分数不自动证明私有机制泛化。

### 11.5 每个子协议必须冻结的统计决策

本总纲不注册具体阈值。每个阶段的机器 config 必须在运行前明确一个主要
estimand、一个主要 contrast、固定分母、样本/精度依据和完整结果解释矩阵；
“更好”“接近”“稳定”“合格”都不能在看过结果后临时定义。其余指标标为
secondary/diagnostic，并完整报告但不得替代主问题。

---

## 12. 每次服务器交接必须保存的最小工件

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

## 13. 当前推进位置

Stage 1A、Stage 1B-replay 与 Stage 2 已经分别建立正式实验包；实验包、代码检查或服务器
回传模板不等于模型结果，实际状态必须由各自冻结工件判断。

Stage 2 参考包已经注册并实现“当前/历史 RGB + oracle typed rule + GoalSpec → 下一动作”的
直接决策与自然闭环检验，但尚未产生服务器训练或 confirmation 结果。Stage 1 的剩余执行
与 Stage 2 的服务器执行可以并行；只有共享数据、接口或有效性基础发生问题时才互相阻塞。

---

## 14. 建议目录结构

总纲只固定 Stage 目标，不预建尚未注册的空目录。当前已经存在：

```text
arc_agi3_autonomous_discovery_program/
  README.zh.md
  stage_01_active_goal_discovery_v1/
  stage_01b_history_reader_replay_v1/
  stage_02_oracle_rule_conditioned_action_v1/
```

Stage 3–8 只有在各自科学问题正式注册时才创建目录和具体协议，避免让规划名称
被误解为已经实现或已经取得结果。

---

## 15. 外部方法与官方资料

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
