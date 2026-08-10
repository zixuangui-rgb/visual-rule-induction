# SwitchDoor J6.1 长历史与状态保持 direct latent 实验协议

## 1. 为什么做这一轮

J6 已经测试过 `observed JEPA latent → projector → LLM → 规则`，但每题只有三帧、每帧把 49 个空间 token 压成 4 个 soft token。三帧在无噪声符号层面足以唯一确定当前四条规则，却只有一次证据链：任何一帧的门、开关或位置语义在压缩中丢失，都可能使整条规则失败。早期 RGB 基线使用更长的 7–10 action 历史，因此不能把 J6 的剩余误差全部归因于 JEPA encoder 或 LLM。

J6.1 不引入 predictor，也不改变最终任务。它只改进 direct observed-latent 接口：保留更多 soft tokens、提供与 RGB 基线匹配的长历史、显式编码帧时间和 incoming action，并在规则训练期间持续约束任务相关的完整可见状态。

## 2. 唯一主要问题与结论边界

主要问题是：在固定四规则 SwitchDoor DSL、冻结 V-JEPA encoder 和全新 confirmation roots 上，J6.1 的完整接口能否从真实 observed latent 长历史中恢复两字段规则，并在 IID、布局 OOD、动作模式 OOD 和二者组合 OOD 的注册 strata 上保持反事实规则敏感性？

正结果只说明这个经过合成状态监督的接口在当前任务上可用。它不能说明：

- JEPA 优于 RGB、DINO 或其他视觉 encoder；
- predictor、世界模型规划或闭环控制已经有效；
- 模型学会了任意动作条件动力学或未知 DSL；
- 已经解决 ARC-AGI-3、EM/BoLT 或开放代码生成。

## 3. 模型真正收到什么

每一真实帧只在离线预处理时进入冻结 V-JEPA。冻结的 feature contract 是：896 RGB PNG 经短边 384 的 bilinear antialias resize、384 center crop、ToTensor 和 ImageNet mean/std 归一化，形成单帧 `[B,3,1,384,384]`；encoder 原生输出 `[B,576,768]`，在 CPU float32 上从 24×24 adaptive-average-pool 到 7×7，再缓存为 float16 `[49,768]`。adapter 必须现场声明并匹配这条完整路径；仅 checkpoint 和输出 shape 相同不够。随后共享 learned-query resampler 产生每帧 16 个 LLM-width visual soft tokens。第一帧的 incoming action 为 `START`；后续帧使用从上一帧到当前帧实际执行的动作。该动作的 learned embedding 和固定正弦帧时间编码加到当前帧的 16 个 visual tokens 上，不额外插入 action soft token，也不增加 temporal Transformer。

LLM 输入按时间交错：

```text
H0: <16 visual soft tokens with time=0, incoming=START>
Action H0->H1: <ordinary text action>
H1: <16 visual soft tokens with time=1, incoming=that action>
...
```

动作文本仍保留，避免新版因接口改造反而少看信息。主输入禁止出现 RGB/pixel values、七字段状态文字、probe/observer 输出、C0–C3、答案、root/split/sample ID、文件路径、hash 或 scorer 元数据。私有状态和规则只能用于监督、审计和评分。

本轮全部 latent 都来自真实观测帧，没有 predictor 或 imagined frame。

## 4. 数据设计

所有运行数字和合法枚举以 `config/experiment.json` 为唯一事实源。本节只说明结构。

### 4.1 长历史与可解性

历史直接沿用已审计 RGB 基线的生成合同：每题包含 7–10 个离散动作和相应的 8–11 帧，覆盖 mapping 与 response witness，并包含注册的 blocked-move no-op。一个 root 内 C0–C3 使用同一条与规则无关的动作脚本、相同布局和相同初始条件；否则动作序列本身可能泄漏规则。求解器必须同时验证符号历史和渲染历史都唯一确定规则，且所有声明帧都确实进入 encoder 和 bridge。

三帧消融不是随意截取前三帧，而是从同一长历史中注册地抽取“重复交互开关的前态、第一次交互后、第二次交互后”三帧及两个 `INTERACT`。这样短历史本身仍可解，并与旧 J6 的证据形式对应。

### 4.2 独立单位和划分

统计独立单位是 root family，不是帧、episode、规则类或 training seed。每个 root 内严格包含 C0–C3 四题。train 和 dev 使用 IID source split；confirmation 共 256 个从未进入训练和选择的 roots，预先分成四个互斥 strata，每个 64 个。四个 strata 必须分别报告；总体分数是等权 root macro，不把 strata 差异隐藏成伪精度。

root、视觉语义 orbit 和 PNG 内容跨 train/dev/confirmation 不得重叠。参考实现为了冻结统一的数据与 latent 身份，会事先物化并编码 confirmation，但它绝不能进入训练、选择、人工样例检查或中间评分。只有 arm、recipe、epoch、prompt 和三个 final checkpoint 全部冻结后，才允许解盲 private label 并进行一次正式评分。这里是协议与记录层隔离，不冒充操作系统访问控制；若服务器具备真正的权限隔离，可进一步把 confirmation 私有文件封存到该时点。

### 4.3 七字段状态监督

每帧 gold observable state 来自环境求解器，而不是已有 probe。完整字段是 agent、红蓝开关、红蓝门的位置以及两扇门的开闭状态。门的位置和状态在 head 内合并为 98 类 joint target，因此共有五个分类 head，但覆盖全部七字段。

这是 privileged synthetic supervision。高状态准确率只能说明这些字段可由训练后的 bridge/head 读出，不能写成 JEPA 无监督地产生了人类符号。

## 5. 模型架构

### 5.1 视觉 bridge

每帧 49 个空间 latent 加 learned patch position，经 16 个 learned query 做 cross-attention resampling，再由两层 MLP 映射到 LLM embedding 维度。bridge 跨帧共享。16 而非 49 是本轮明确选择的中等压缩点；不声称它是全局最优。

### 5.2 时间与动作

固定正弦时间编码显式区分帧编号，并避免把可训练绝对位置限制在某一个训练长度。incoming-action embedding 表示产生当前帧的动作，H0 使用独立 `START`。LLM 自身负责跨帧聚合；首版不增加 temporal Transformer，以免同时引入新的容量变量。

### 5.3 固定状态 head

state head 读取“加入时间和动作之前”的每帧 16 个 visual tokens。这样它监督的是 `49→16` 压缩本身，而不能借其他帧猜当前状态。A1 完成后 state head 永久冻结；A2 和 B 的状态损失仍通过这个固定 head 反向传播到 bridge。若 head 与表示一起继续移动，“状态仍可读”将失去稳定参照。

## 6. 三阶段训练

### A1：直接状态保持

- 输入：单帧 observed `[49,768]` latent。
- 目标：完整七字段状态，通过五个等权 categorical heads 计算。
- 更新：bridge 和 state head。
- 冻结：V-JEPA 与 LLM。
- 结束后：保存并冻结 state head。

### A2：状态到冻结 LLM 的语义对齐

- 输入：单帧 latent soft prefix。
- 目标：固定键序的七字段 JSON。
- 更新：bridge。
- 冻结：V-JEPA、LLM、A1 state head。
- 损失：目标 JSON token loss 加经固定 head 的状态锚定损失。

A1 提供稳定、可审计的状态读出器；A2 用冻结 LLM 的状态 JSON token loss 训练 bridge，使 soft-token 接口更贴近语言模型。本轮不另外用自由生成分数宣称“A2 已能稳定输出状态 JSON”：状态保持只由冻结 A1 head 评估，接口对 LLM 的最终效用由 B 阶段规则候选评分判断。

### B：长历史到规则

- 输入：有序长历史 soft tokens、普通文本动作及显式 time/incoming-action encoding。
- 目标：固定两字段规则 JSON。
- 初始化：A2 bridge 和冻结 A1 state head。
- 损失：规则 target-token loss，加每帧固定 state-head anchor。
- FULL 的两个可选 recipe：仅训练 bridge；训练 bridge 加语言主干 rank-16 LoRA。V-JEPA、token embedding、LM head 和 base LLM 始终冻结。

所有 recipe 使用同一数据顺序、有效 batch 和统一完整训练 horizon，只在注册 epoch 保存 checkpoint。projector-only 与 LoRA 只在 FULL 之间选择；消融不能被选为 final 模型。分数相同先选参数更少的 projector-only，再选更早 epoch。

选择冻结后，选中的 FULL recipe 在 train+dev 上从原始起点完成三个注册 seed。只保留三次全部结果，不挑最好 seed。

## 7. 最小开发实验矩阵

开发阶段只包含 config 注册的六个 arm：FULL 两种 recipe、4-token、三帧、移除 B 阶段固定状态锚点，以及 matched J6 reference。

- `matched_j6_reference` 在相同 train/dev roots 和 J6.1 开发预算下实现与旧 J6 **接口匹配**的参考：4-token、注册三帧、无显式 time/action、两阶段 target-only。它回答“整套 J6.1 是否优于这个匹配旧接口的参考”；它不是对某次历史 J6 运行的逐位复现。
- `four_token` 与 FULL 只比较压缩容量的局部作用。
- `short_history` 与 FULL 只比较证据长度的局部作用。
- `no_state_anchor` 共享 A1/A2，只在 B 移除固定 head 的状态保持损失，因此它只回答“规则训练期间继续锚定状态是否有帮助”，不能代表从未使用任何状态监督。

这不是完整因子实验。FULL 相对 matched reference 的差值属于改进包整体效果；没有对应消融时不得把增益拆给单一组件。

## 8. 评分和诊断

主评估不自由生成。对四个 canonical JSON 计算长度归一化条件 log-likelihood，固定顺序打破完全平分，只选得分最高者。这样把规则语义能力与 JSON 截断分开。

主指标是 root-macro single-factor edge exact：同一 root 内 mapping 边和 response 边的两个端点都完整预测正确，边才算正确；先在 root 内平均，再跨 roots 平均。辅助报告普通 full-rule exact、两个字段 exact、预测分布、混淆矩阵、七字段状态 exact 及 A2 到 B 的状态变化。状态评估按唯一的 `frame_id × root_id` 关联计算 root macro；训练中的 anchor 则按注册 frame occurrence 施加，因此两者分别表示“保留了多少状态”和“训练时施加了多少约束”，不能混成同一分母。

dev 上可用同一 FULL checkpoint 做 history masked、cross-root swap、动作序 shuffle 和帧序 shuffle。它们不进入选择，也不设阈值。shuffle 下降至多说明模型对该输入因素敏感；当前 DSL 若缺少严格匹配的动作反事实，不能据此宣称学会一般因果动力学。

最终对三个 seed 先在同一 root 内平均，再以 root 为 bootstrap 单位。不得把 `3 × roots` 当成更多独立样本。

## 9. 什么会使实验无效

只有破坏科学问题的情况才停止，例如：历史不可解；C0–C3 使用不同动作脚本；split/orbit/PNG 泄漏；帧、动作、状态或 latent 错位；模型读到禁止字段；错误 checkpoint；V-JEPA 或冻结 head 被更新；消融参与正式选择；confirmation 影响训练；样本被静默移出分母；非有限损失或 candidate score。

以下不是停止条件：分数低、恒猜、LoRA 变差、状态 head 下降、shuffle 没影响、某个 OOD stratum 很差或置信区间跨零。它们必须完整报告。

## 10. 服务器可适配内容

服务器 Agent 可以调整依赖版本、设备拓扑、模型加载 API、单/多卡策略、microbatch 与梯度累积、缓存和输出路径、attention backend、容器和调度方式。适配后必须保持科学 config 中的数据、有效 batch、训练范围、比较变量、评分分母、seed 角色和 confirmation 隔离，并在报告中记录实际环境与协议偏差。

每个硬检查都必须对应数据泄漏、输入错位、比较失配或结论越界等具体风险；不得因 Git 不 clean、服务器路径不同、GPU 型号不同或模型分数低而中止完整计划。
