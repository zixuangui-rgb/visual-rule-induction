# SwitchDoor J6.2：无状态锚定的因子均衡 direct-latent 训练协议

## 1. 背景与唯一问题

J6 已证明“真实观测 JEPA latent 经 projector 后接入 LLM”是一条可以训练的路线。J6.1 扩大为长历史与每帧 16 个 soft token，并在规则训练期间用冻结 state head 持续约束 projector；其正式主臂在 confirmation 上失败，而同一 dev 工作点的受控 no-anchor 诊断显示：移除 B 阶段 anchor 后 `door_response` 从约随机恢复到近乎全对，但 `switch_mapping` 仍接近随机。这个诊断足以提出修复假设，却不是 no-anchor 泛化已获正式确认。

因此 J6.2 不继续微调 anchor 权重，也不引入 predictor。它只回答：

> 在同一套长历史、16-token、时间/动作增强的 observed-latent 接口上，三字段状态预对齐和 rank-16 LoRA 是否能分别或共同提升两项隐藏规则的泛化恢复？

本轮同时修复旧训练损失：JSON 键名和标点不再贡献训练 loss，`switch_mapping` 与 `door_response` 两个语义值各占一半权重。

`config/experiment.json` 是数字、枚举、seed、arm 和选择规则的唯一机器可读事实源。本协议解释这些配置的科学含义。

## 2. 能够与不能够得出的结论

正结果最多说明：在固定四规则 SwitchDoor DSL 中，冻结 observed V-JEPA latent 经该监督式 projector/LLM 接口后，可以在未见 root 上恢复两项规则；单一 dev seed 的 2×2 结果只对状态预对齐流程和 LoRA 的作用给出开发性估计，不能写成跨训练 seed 的确认性因果结论。

本实验没有 RGB 或其他 encoder 对照，不能证明 JEPA 优于 RGB、其他视觉 encoder 或结构化 observer；没有 predicted latent，不能评价 predictor；没有策略 rollout，不能证明规划或控制；也不能外推到开放式程序归纳、EM、ARC-AGI-3 或一般世界模型。

## 3. 模型真正接收什么

主路径固定为：

```text
8–11 张真实环境帧
→ 冻结 V-JEPA
→ 每帧 observed [49,768] latent
→ 共享 16-query projector
→ 加入帧时间与 incoming-action embedding
→ 与普通文本动作按时间交错送入 LLM
→ 两字段规则 JSON
```

V-JEPA 的预处理、checkpoint、24×24 patch 到 7×7 pooling 以及 float16 cache 合同按配置冻结。全部 latent 来自真实观测帧，不包含 predictor 或 imagined frame。

对第 0 帧使用 incoming action `START`；后续帧使用“上一帧到当前帧实际执行的动作”。同一动作仍作为普通文本放在相邻帧之间。首版不增加 temporal Transformer，由 LLM 在历史序列上完成跨帧聚合。

规则训练和规则评估时，LLM 不得看到 RGB/pixel、三字段或其他结构化状态、observer/probe 文本、规则 ID、root/split/sample ID、路径、hash、答案或 scorer 元数据。三字段 JSON 是 Stage A 的监督目标，不是 Stage B 的输入。

## 4. 数据设计与扩大后的规模

统计独立单位是 `root_family_id`，不是单帧、单题或训练 seed。一个 root 固定包含四个规则配置，因此每个 root 同时平衡两个二值规则因子。正式规模扩大为：

| split | roots | 四规则 episodes |
|---|---:|---:|
| train | 2048 | 8192 |
| dev | 256 | 1024 |
| confirmation | 512 | 2048 |

confirmation 预先分为 IID、layout OOD、action OOD、combined OOD 四层，每层 128 roots。四层分别报告；overall 是 512 roots 的等权 root macro。

### 4.1 长历史与可解性

每题包含 7–10 个动作及相应的 8–11 帧。历史必须同时提供 mapping witness 和 response witness，并包含注册的 blocked-move no-op。一个 root 内四条规则轨迹使用相同布局、初态和规则无关动作脚本；否则动作序列本身可能泄漏答案。求解器必须验证符号历史和渲染历史都能唯一确定规则，且每一张声明帧和每一个动作都确实到达 encoder/projector。

### 4.2 新鲜划分与 J6.1 隔离

J6.2 的 train、dev、confirmation 全部由新 seed 生成。三者的 root、视觉 orbit、layout hash 和 PNG hash 互不重叠；同时必须与配置中登记的 J6.1 协议在这四种身份上不重叠。服务器通过 runtime 中可适配的 prior data 目录或可信身份索引完成审计，路径本身不是科学条件。

用户批准的初版计划曾考虑让冻结的原 J6 三个 seed 在新 confirmation 上作参考。进一步接口审查后，本轮有意不把它混入正式 2×2 或主 confirmation：原 J6 的固定输入是 3 帧、每帧 4 soft tokens 与两次 `INTERACT`，J6.2 则是 8–11 帧、每帧 16 tokens、time/incoming-action 与 7–10 个混合动作，旧 checkpoint 不能直接消费同一份暴露。若在同 root 上另外重建 J6-compatible 三帧输入，差值会同时混入证据长度、token 容量、时间/动作编码、loss、训练规模与 OOD 定义，尤其无法与 action-OOD 层作同义比较。因此旧 J6/J6.1 分数只作历史背景；本轮可归因的组件结论来自内部 2×2 设计。若未来确实需要，可在本轮解盲后单独定义一个不参与选择和主 claim 的 system-level 历史 benchmark。

dev 和 confirmation 在本轮前不得被查看、评分或用于 prompt/超参数调整。confirmation 可以预先物化和编码以冻结 artifact 身份，但在 arm、epoch、prompt 和三个 final checkpoint 全部冻结前，不得解盲标签或评分。

### 4.3 Stage A 的三字段状态数据

三字段只保留与当前规则证据直接相关的观测事实：

- `agent_on_switch ∈ {none, red, blue}`；
- `red_door ∈ {closed, open}`；
- `blue_door ∈ {closed, open}`。

位置、墙体、开关坐标和门坐标不再监督。near-layout 的正式规则历史不会出现 `agent_on_switch=none`；若直接沿用，会把这个未见状态值和 layout OOD 混在一起。因此每个 train/dev root 额外渲染一张只供 Stage A 使用的 neutral-floor 观测，四种门开闭组合在各 split 内严格均衡，位置由注册 seed 与 root 在全部合法 neutral floor 中确定性选择，避免固定位置泄漏 `none`。这张图不进入任何 Stage B 规则历史、prompt 或 confirmation。

Stage A 每个 epoch 使用 train 中全部 unique root-frame observations。每个 root 内先按 `agent_on_switch ∈ {none, red, blue}` 分组，把三类以最小确定性循环补到该 root 的最大类 support；再把每个 root 的平衡块循环到全体 root 的最大块长，从而同时保证三类与 root 等权。每张唯一帧至少出现一次。receipt 必须分别报告唯一帧数、三类内补采样、root 间补采样和总 occurrences；协议不把重复 appearance 写成额外独立样本。状态标签来自环境求解器，是 privileged synthetic supervision；它只用于训练和诊断，绝不进入规则输入。

## 5. 2×2 开发设计

本轮只有四个 arm，全部参与 dev 选择：

| arm | Stage A 三字段预对齐 | Stage B LLM LoRA |
|---|---|---|
| `direct_projector_only` | 无 | 无 |
| `direct_projector_plus_lora` | 无 | rank 16 |
| `state_prealigned_projector_only` | 有 | 无 |
| `state_prealigned_projector_plus_lora` | 有 | rank 16 |

这是一套完整 2×2 流程设计，可在同一 dev roots 上估计：

- 状态预对齐的平均作用；
- LoRA 的平均作用；
- 两者是否存在交互。

这里的“状态预对齐因子”是**加入当前预算的完整 Stage A 流程**。prealigned arms 比 direct arms 多了训练步，因此其差值同时包含三字段语义监督与额外优化计算的作用；本轮只能估计“按本协议加入三字段预对齐流程”的实践效应，不能把差值严格归因于三字段语义内容本身。为保持实验收敛，本轮不再增加等计算量伪目标对照。

四个 arm 使用同一个开发 seed 和相同 Stage B root-quartet 顺序。两个 direct arm 从同一注册 raw projector 初始化开始（参考实现可用同 seed 确定性重建，并以逐参数 identity 核验，不要求依赖同一个路径）；两个 prealigned arm 从由**同一 raw 初始化**训练得到的同一 Stage A checkpoint 开始；LoRA 只在配对起点冻结后新建。开发报告必须共同绑定 raw-projector identity 与完整 5-epoch Stage B data-order identity，避免不同初始化或数据顺序混入 2×2 差值。

## 6. 训练流程

### 6.1 Stage A：三字段状态预对齐

Stage A 只在两个 `state_prealigned_*` arm 之前运行一次，并由二者共享 checkpoint：

- 输入：单帧 observed `[49,768]` latent，经同一个 16-token projector 后接冻结 LLM；单帧上下文固定为 `frame_index=0, incoming_action=START`；
- 目标：固定键序的三字段状态 JSON；
- 更新：projector；
- 冻结：V-JEPA、LLM base、token embedding 与 LM head；
- 不创建、不保存 classifier state head；
- loss：只覆盖三个语义值 span，先在字段内平均 token CE，再让三个字段各占 `1/3`；prompt、键名和 JSON 标点不计 loss。

Stage A 固定跑配置登记的完整 epoch，不根据状态准确率提前停止或续训。其 dev 状态候选评分只用于诊断“projector 是否已向冻结 LLM 对齐这三项状态”，不参与 arm 或 epoch 选择，也不是性能硬门。

### 6.2 Stage B：长历史规则 SFT

四个 arm 的 Stage B 输入、数据和训练长度完全一致，仅改变 2×2 因子：

- target 是固定两字段规则 JSON；
- 训练 loss 只覆盖 `switch_mapping` 和 `door_response` 的值 token；
- 每个字段先对自身 token CE 取平均，再各乘 `0.5`；
- prompt、JSON 键名、引号、冒号、逗号和括号均不计 loss；
- root quartet 作为采样块，完整 quartet 进入同一有效 batch，保证每一步都平衡 same/cross 与 open-only/toggle；
- projector 始终可训练；LoRA arm 额外训练语言主干 linear modules 的 rank-16 LoRA；
- V-JEPA、LLM base、token embedding 与 LM head保持冻结。

Stage B **不存在** state head、state loss 或 state anchor。Stage A 只改变 projector 的初始化，不在 Stage B 持续施加第二目标。

每个 arm 完整训练 5 epochs，并保存第 1、3、5 epoch 的注册 checkpoint。低分、恒猜或某 arm 变差都不是停止条件。

最终重训若冻结选择的是第 1 或第 3 epoch，只在相应 epoch 停止，但 cosine scheduler 仍以注册的 5-epoch trajectory 为总 horizon；否则最终模型不会复现开发阶段被选择 checkpoint 的训练 recipe。

## 7. 开发选择、最终训练与 confirmation

### 7.1 开发选择

四个 arm 的全部注册 epoch 都在同一个新 dev 上评分。按下列预定顺序唯一选择一个 arm/epoch：

1. `root_macro_single_factor_edge_exact` 较高；
2. `root_macro_full_rule_exact` 较高；
3. 可训练参数较少；
4. epoch 较早；
5. 配置中的 arm 顺序。

history-masked 和 cross-root history swap 只做机制诊断，不进入选择，也不设下降阈值。

### 7.2 最终训练

冻结 arm 和 epoch 后，胜出方案在 train+dev 上从注册起点独立训练三个 final seeds。若胜出 arm 使用预对齐，每个 seed 都从自己的原始 projector 初始化重跑 Stage A，再跑已冻结 epoch 数的 Stage B；不挑最好 seed，也不删除失败 seed。

三个 checkpoint 全部完成后，先冻结一份同时绑定 selection、三个注册 seed 与实际权重成员的 final bundle，再对一次性 confirmation 评分。每题对四个 canonical 规则 JSON 评分时，只读取两个规则值 span：各 span 内 token log-likelihood 先平均，再各占 `0.5`，选总分最高候选；键名与标点不进入分数，字段不会因 token 数求和产生直接长度偏置，也不依赖自由生成或 JSON 截断。Stage A 的 12 个状态候选同理只读取三个值 span并各占 `1/3`。三个 seed 在同一 root 内先平均，再做 root macro 和以 root 为单位的 bootstrap；不得把 `3 × roots` 当成更多独立样本。该 bootstrap 区间条件于这三个已注册训练 seed，反映 root 抽样不确定性，不覆盖更广泛的训练-seed 方差。

## 8. 指标和因子解释

主指标是 `root_macro_single_factor_edge_exact`：同一 root 内，当 mapping 或 response 单独变化时，一条边的两个端点都必须完整预测正确，边才算正确。它能惩罚恒猜和只学一个字段的模型。

辅助指标包括 full-rule exact、mapping exact、door-response exact、预测分布和混淆矩阵。Stage A 另报告三字段 full exact、逐字段 exact、每个字段取值的 exact 与混淆矩阵，尤其单独检查 `agent_on_switch=none`；这些状态指标不进入主结论。

dev 上的预注册 2×2 contrast 使用配对 roots：

```text
prealignment-process main effect
= 1/2 × [(prealigned, projector − direct, projector)
       + (prealigned, LoRA − direct, LoRA)]

LoRA main effect
= 1/2 × [(direct, LoRA − direct, projector)
       + (prealigned, LoRA − prealigned, projector)]

interaction
= (prealigned, LoRA − prealigned, projector)
 − (direct, LoRA − direct, projector)
```

这些 contrast 解释注册开发 seed 下“是否加入 Stage A 流程”和“是否加入 LoRA”的实践作用；前者不能剥离三字段语义监督与额外计算。配对 root bootstrap 只反映 root 抽样不确定性，不覆盖训练 seed 方差；由于三个 final seeds 只训练胜出 arm，本轮不能把开发 contrast 写成跨训练 seed 的确认性因果效应。正式泛化证据来自冻结胜出方案的 confirmation，不能把 dev 最优分数当成确认结果。

## 9. 结果如何影响下一步

- prealignment 两个配对差值一致为正：开发性证据支持当前三字段预对齐流程有帮助，但不代表持续 state anchor 有帮助；
- direct arm 更好：开发性证据支持删除 Stage A，保留更简单的直接规则训练；
- LoRA 主效应为正：开发性证据支持后续保留小规模语言适配；否则优先 projector-only；
- 只有组合 arm 提升：报告交互，不把效果错误归给单一组件；
- `door_response` 高而 mapping 仍接近随机：瓶颈仍是跨颜色对应关系，不应回退到有害 anchor；
- 所有方案都低：这是有效负结果，应检查表示/任务接口，而不是以低分为由删样本、重跑错题或临时改 prompt。

无论 dev 分数高低，都按预定选择规则完成三个 final seeds 和一次 confirmation，除非发生第 10 节的有效性失败。

## 10. 实验无效与普通负结果

以下情况会改变研究问题，必须停止并修复或记录新协议：历史不可解；root 内四题动作脚本不同；J6.2 split 间或与登记的 J6.1 在 root/orbit/layout/PNG 上重叠；帧、动作和 latent 错位；模型看到禁止字段；V-JEPA 被更新；Stage B 出现任何 state head/loss/anchor；四个 arm 起点或数据顺序不配对；confirmation 影响选择；注册样本被静默移出分母；loss/candidate score 非有限；语义值 loss 权重或固定候选评分被改变。

以下只是实验结果，不是停止理由：准确率低、恒猜、LoRA 变差、Stage A 状态准确率低、负对照不下降、某个 OOD 层很差或置信区间跨零。

## 11. 服务器工程适配范围

服务器 Agent 可以按真实环境调整 Python/CUDA/PyTorch/Transformers/PEFT 版本、模型加载 API、单卡或多卡、FSDP/DeepSpeed/Slurm/容器、cache 和输出路径、attention backend、microbatch 与梯度累积、worker 及等价的分布式实现。适配后必须保持数据身份、有效 batch、2×2 唯一变化项、训练范围、语义值 loss、选择规则、固定分母和 confirmation 隔离，并在报告中记录实际实现与协议偏差。

不要求 clean Git、特定 GPU 型号、单卡、固定绝对路径或某个框架内部 tensor 名称；这些与科学问题无关，不应成为启动硬门。
