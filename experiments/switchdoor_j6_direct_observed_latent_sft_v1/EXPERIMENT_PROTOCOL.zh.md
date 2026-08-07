# SwitchDoor J6 直接 observed JEPA latent 规则恢复实验协议

## 1. 背景与本轮位置

前面的 J4/J5 已经说明：把视觉历史先经冻结 JEPA encoder 和监督 probe 整理为少量结构化记录后，LLM 能较稳定地读出固定 SwitchDoor 规则；把真实后继状态换成 predictor 预测状态会造成小幅但真实的端到端损失。这些结果验证的是“probe→文字接口”和 predictor 插入误差，尚未回答最初设想中的关键问题：**LLM 能否直接使用 JEPA 的连续 latent，而不依赖人工状态字段？**

J6 因而是一个接口资格实验，不是完整世界模型。它先使用真实 observed latent，把 projector/LLM 对齐问题与 predictor 误差分开。只有这条路径工作后，才有理由在后续实验中把 observed latent 换成 predicted latent。

## 2. 唯一主要问题

在固定的四规则 SwitchDoor DSL、冻结 V-JEPA encoder 和未进入 J6 训练/选择的 confirmation roots 上，经过监督训练的轻量 projector（必要时再加小 LoRA）能否让 LLM 仅从多帧 observed latent 历史中恢复完整两字段规则，并且预测随同一地图的不同规则历史变化？

本轮可支持的最大结论是：某个固定 direct-observed-latent 接口在当前合成任务上通过资格验证。它不能证明 predictor 有用、JEPA 优于其他视觉编码器、模型学会 MOVE/一般动作条件化、规划、未知 DSL、EM/BoLT 或 ARC-AGI-3。

## 3. 模型真正看到什么

每个规则样本只有一条三帧历史，而不是三个 probe ensemble 产生的重复结构化记录：

```text
system：规则字段和合法值说明
user：H0 <4个soft tokens> INTERACT H1 <4个soft tokens>
      INTERACT H2 <4个soft tokens>
assistant target：固定两字段规则 JSON
```

每张 896×896 PNG 只在预处理阶段进入冻结 V-JEPA encoder。除 Git commit 和 checkpoint 外，提取器还只针对本次实际导入的 V-JEPA Python 模块逐文件核验其内容与注册 commit 一致，不要求服务器整个仓库 clean。encoder 的 `[576,768]` patch 表示按既有确定性路径池化为 `[49,768]`，随后由共享 projector 压缩为每帧 4 个 LLM-width soft tokens。projector 参数和优化器主状态保持 FP32，只在把 soft tokens 插入 LLM 时转换到其 embedding dtype。动作以普通文本 token 放在对应帧之间，明确时序位置。

主路径明确禁止向 LLM 提供：RGB/pixel values、probe 或 observer 输出、门/开关状态文字、坐标、世界规格、C0–C3、答案、root/sample/split ID、文件路径、hash、scorer 字段。私有状态和规则只允许作为监督目标或评分真值。

本轮没有 predictor：`H0/H1/H2` 都是环境真实渲染帧的 observed encoder latent。

## 4. 数据与可解性

### 4.1 独立单位和规模

统计独立单位是 root，不是图片、episode 或训练 seed。

| 用途 | train | dev | confirmation |
|---|---:|---:|---:|
| Source roots | 1024 | 64 | 128 |
| Stage A 唯一帧 | 6144 | 384 | 768 |
| Stage B roots | 512 | 64 | 128 |
| Stage B episodes（每 root 四规则） | 2048 | 256 | 512 |

Stage A 使用同一 source root 的 support 与 query 帧，但先按 PNG 内容去重；重复出现不会被虚报为新的独立样本。Stage B 只使用 support history。confirmation 不进入训练、checkpoint/epoch/recipe/prompt 选择或故障以外的重跑决策。

### 4.2 同 root 反事实设计

每个选中 root 固定布局、物体位置和 support switch，同时生成 C0–C3 四条规则历史。类别在每个 root 内严格均衡，因此地图外观本身不能预测规则。完整 `H0→INTERACT→H1→INTERACT→H2` 必须由环境求解器现场验证为唯一确定规则。

source roots 已按既有 D4 几何对称与全局红蓝交换的视觉语义轨道分割；split 间 root、orbit 和 PNG 字节不得重叠。confirmation 使用上游 `final` 的前 128 roots；它们在 J6 中严格不进入训练和选择。仓库内没有发现这些 roots 被既有 direct-latent LLM 实验使用的记录，但本协议不把它们描述为“整个项目从未接触过”的全新数据。渲染后再次核验每张 PNG 的可见元素与符号状态一致，latent cache 必须与 PNG 内容身份一一对应。训练和评估均现场计算同一个轻量 `input_artifact_identity`：它绑定正式 data receipt、其中全部 JSONL 的已审计 hash，以及 feature contract/index；因此换错数据或 latent cache、跨条件不再配对时会停止，但无需反复 hash 全部 PNG。

### 4.3 Stage A 标签的性质

Stage A 标签由合成环境的 gold observable state 现场重算，只包含：agent 当前位于哪种颜色开关、红门状态、蓝门状态。它不来自 probe，避免循环继承 probe 误差；也不包含规则、变化门、下一状态或 transition 摘要。

这属于 privileged synthetic supervision。因此即使实验成功，也不能写成“JEPA 无监督自动产生了人类可读规则语义”。正确表述是：监督对齐后的 direct latent 接口能够完成规则恢复。

## 5. 两阶段监督训练

### Stage A：单帧 latent 的语义对齐

- 输入：一张真实观测帧的 JEPA latent。
- 目标：三个可见状态字段的 canonical JSON。
- 冻结：V-JEPA encoder、整个 LLM、token embedding、LM head。
- 训练：只更新 projector，固定 2 epoch。
- 损失：只覆盖目标 JSON token；prompt 和 soft-prefix 位置均为 `-100`。
- 评估：在 dev 上对全部合法状态 JSON 做条件似然选择，主看三个字段全部正确的 exact。

Stage A 的目的只是给 projector 一个小而明确的视觉语义起点。它不接收历史或动作，也不能学到规则。本协议没有额外的 `rule-only/no-Stage-A` 训练臂，因此不能把最终成功严格归因为 Stage A 本身；J6 验证的是完整两阶段流程。

### Stage B：完整历史到规则

- 输入：有序 `H0–INTERACT–H1–INTERACT–H2` latent history。
- 目标：`switch_mapping` 与 `door_response` 的 canonical JSON。
- 从 Stage A projector 初始化。
- 两条固定 recipe：`projector_only`；`projector_plus_lora`（固定 rank 16）。
- 每条 recipe 在同一 train 数据、同一 selection seed、同一 Stage B batch 顺序和统一的 5-epoch cosine 调度 horizon 下只训练一条轨迹，并从该轨迹保存 1/3/5；禁止分别启动 horizon 为 1、3、5 的三次训练。
- Dev 选择顺序：单因素 edge exact 更高；再比 full-rule exact；再优先更少可训练参数；再优先更早 epoch。

所有选择冻结后，才把 train+dev 合并。三个注册 final seed 各自从原始基座重新完成 Stage A 和被选中的 Stage B recipe；Stage B 仍复用统一的 5-epoch 调度 horizon，只保存并评估 development 选中的那个 epoch。随后才一次性评估 confirmation；任何 Stage A 或 Stage B confirmation 入口都必须读取同一份已冻结的 development selection 记录。三次 seed 都必须报告，不允许只保留最好一次。

服务器可更换兼容的训练后端和并行方式，但必须保持每阶段的训练数据、更新范围、全局有效 batch、epoch 语义、seed 对应关系和比较公平性。若从本地 snapshot 加载语言模型，需要核验并记录它对应同一注册 commit；训练与评估现场比较该来源身份。V-JEPA 在所有阶段始终冻结。

## 6. 输出和评分

LLM 的语义输出空间只有四个合法规则 JSON。主评估不使用自由生成，而是对四个 canonical candidate 计算目标 token 的长度归一化条件 log-likelihood，选择得分最高者。这样可避免此前出现的长 thinking、截断和 JSON 格式错误把规则语义分数吞掉。

主指标是 `root_macro_single_factor_edge_exact`：在同一 root 内分别检查只改变 mapping 的边和只改变 door response 的边；一条边两端的完整规则都预测正确才算通过，然后先在 root 内平均。最终 headline 先在同一 root 内平均三个注册 training seed，再跨 128 roots 平均并只对 roots 做 bootstrap；三个 seed 的单独结果和范围也必须保留，不能把 `3×128` 当成 384 个独立样本。辅助报告 full-rule、两个字段 exact、预测分布和混淆矩阵。

这比普通四分类准确率更严格：恒猜某一类即使得到 25% full-rule，也无法通过任何完整反事实边。注册样本缺失或 candidate score 非有限意味着计算尚未有效完成：修复基础设施后必须补完同一冻结样本，绝不能删除难题或改变分母。这是完整性修复，不是性能门。

## 7. 必要诊断条件

所有诊断复用同一 checkpoint、confirmation root、prompt 合同和四候选 scorer，不进入训练与选择。

- `history_masked`：三帧 latent 全置零，动作骨架保留。同一输入下四类严格均衡；高分提示身份泄漏或类别先验。
- `middle_frame_only`：保留原三槽位/动作/prompt，只把 H0、H2 latent 置零。精确 H1 状态最多揭示 mapping，不能揭示 response；在均衡四类上 full-rule 信息上限为 50%。
- `final_frame_only`：保留原三槽位/动作/prompt，只把 H0、H1 latent 置零。当前两次 INTERACT 设计中精确 H2 状态能识别两个 open-only 类，并只能在两个 toggle 类中二选一；full-rule 信息上限为 75%，因此不能错误地要求它降到 25%。
- `cross_episode_swap`：同一目标 root 的 C0–C3 四题全部换入同一条、来自另一 root 的完整 latent history，因此四个公开输入完全相同；donor 规则在全部 roots 间严格四等分。这样 donor history 与目标标签不再保持固定可逆映射，full-rule 信息上限为 25%、edge 上限为 0。若正常条件高而该条件不下降，需要检查身份泄漏或类别先验。

正式历史依赖证据预注册为 `full_history − history_masked` 和 `full_history − cross_episode_swap` 的 root 配对差值；同样先在 root 内平均三个 seed，再 bootstrap roots。这些是解释性诊断，不设性能停止阈值。动作始终是两次 `INTERACT`；而且当前四规则可从三帧状态的无序多重集合识别，因此即使正常条件成功，本轮也只能证明“多帧 latent 聚合到规则”，不能证明模型使用了帧顺序、学会 transition reasoning 或一般 action conditioning。

## 8. 什么会使实验无效

只有会破坏研究问题的错误才停止并修复，例如：split/orbit/PNG 重叠；历史并不唯一确定规则；帧与状态错位；latent 和 PNG 身份错配；模型实际读到了 RGB、probe 或标签字段；使用错误 encoder/LLM/checkpoint；V-JEPA 被更新；LoRA 越过注册语言主干范围；confirmation 影响选择；注册题尚未完成或被移出分母；非有限训练或评分；主指标被改成按帧/题目伪独立统计。计算失败修复后必须补跑同一个冻结样本集合。

以下都是有效结果而不是硬失败：Stage A/Stage B 分数低、模型恒猜、projector-only 胜出、LoRA 变差、诊断条件没有下降、三 seed 波动大或置信区间跨 0。它们必须完整报告并用于决定下一步。

## 9. 结果如何影响后续

- 正常条件高、反事实 edge 高、masked 与 swapped 明显较低：支持 direct observed-latent 接口可用；下一步才做 matched `observed latent → predicted latent` 插入实验。
- Stage A 高而 Stage B 低：状态可读，问题更可能在多帧聚合或规则 SFT，不应归咎于 JEPA 无信息。
- Stage A 低：优先检查 projector 容量、token 压缩和对齐数据；这仍不能证明 encoder latent 没有信息。
- 正常 full-rule 高但 edge 低，或 masked/swapped 同样高：更像类别/身份捷径，不能算规则读取。
- projector+LoRA 高于 projector-only：只说明当前接口需要语言模型适配，不能说 LoRA 学会世界模型。
- direct latent 最终仍弱于既有 probe→文字路径：说明人工结构化瓶颈在当前任务上更高效；direct 路线可以继续研究，但不能凭目标偏好宣称胜出。

无论结果如何，本轮都只覆盖固定 SwitchDoor DSL、observed 三帧短历史和两次 INTERACT。
