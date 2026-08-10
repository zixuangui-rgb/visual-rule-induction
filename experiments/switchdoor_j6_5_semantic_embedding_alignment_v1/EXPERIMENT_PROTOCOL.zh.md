# SwitchDoor J6.5：field-level frozen-LLM semantic embedding 辅助对齐

## 1. 唯一研究问题

J6.5 只检验：

> 在相同 observed-latent global-16 projector、生成式对齐和下游规则 SFT 下，加入 field/atom-level 的冻结 LLM 连续语义目标，能否提高未见 root 上的两字段规则恢复？

本实验不是用一个整句 embedding 取代生成训练，也不复现完整 VL-JEPA。semantic regression 是生成式对齐的辅助目标；hidden rule 的四个取值绝不能成为 alignment atom。

共享模型、数据、seed、训练预算、顺序、alignment/rule prompt、评分与确认策略只以 shared core 的 `config/suite.json` 与 `prompts.py` 为执行事实源；本包 `config/experiment.json` 只冻结 semantic target/head/loss，不复制共同数字。semantic target 模板是方法专用监督目标，不是 alignment/rule prompt。

## 2. 与 suite 的关系

J6.5 只新增 `j65.semantic_embedding` 三个 seed checkpoint。对照直接复用 suite 中只训练一次的 `common.global16_reference`。

每个 treatment seed 与相同 seed 的 common reference 配对，固定 raw projector 初始化、visible examples、顺序、生成 loss、optimizer update 数、训练预算和下游 LoRA。唯一变化是 treatment 在 alignment 阶段增加 train-only semantic atom head 与0.25权重的连续语义 loss。

common reference、J6.4–J6.8 共21个 checkpoint 全部冻结前，不得打开共同 confirmation。

## 3. 模型输入与输出

主路径仍是：

```text
8–11帧真实观测 → frozen V-JEPA → observed [49,768]/frame
→ global-16 projector + 时间/incoming-action
→ frozen LLM / 下游 rank-16 LoRA
→ {switch_mapping, door_response}
```

规则阶段不接收 RGB、结构化状态、semantic atom field/target、root/split/hash、gold label、probe 或 predicted latent。atom field、evidence indices 与连续 target 只用于 alignment loss，不能进入 rule prompt 或 checkpoint 推理接口。

## 4. Field-level atom 数据

alignment record 来自同一套可观测 scene/state/spatial/transition/history 目标。每个 semantic atom 必须包含：

- 注册 field；
- canonical observable value；
- 一个或多个显式 `evidence_frame_indices`；
- 所属 root 与 alignment family，仅供分组、配对和统计；
- 不含 `same_color`、`cross_color`、`open_only`、`toggle` 或任何 rule/label/answer 字段。

atom 与每题 `question` 由 suite core 从 J6.2 roots、可观测 state targets 与历史确定性派生。`frame_ids` 只允许宿主侧查找 latent；core 提供给模型路径的 payload 精确为本地 `frame_indices`、`incoming_actions` 和 `question`，backend 再按 frame ID 装载 latent，但不得把 frame ID tokenize。root、rule、record key、root-block key、target和atom元数据都不得进入prompt。没有问题文本的同帧多目标样本无效。

位置、门状态与单步 transition 分开形成 atom，不对完整场景描述只池化一个向量。transition atom 的 evidence 至少覆盖发生变化所需的前后帧，不能仅根据动作字符串构造 target。

独立单位仍是 root。core 先为每条 alignment record 给出已按 root×family 平衡的 `loss_weight`；semantic loss 先在同一 record 的 atoms 内平均，再按该 record weight 归约。一个 record 含更多 atoms 不会获得更高权重，方法代码不得再做 raw atom mean。

## 5. 冻结 LLM 语义 target

每个 atom 使用固定 prompt：

```text
Encode the meaning of this observable SwitchDoor fact.
Field={field}
Value={value}
```

语义 target 固定为同一个注册冻结 LLM 的 `hidden_states[-2]`。tokenizer 必须返回 offset mapping；只选与注册 `value` 字符区间重叠且完整覆盖该值的 token，取均值后 L2 归一化。target 在 `no_grad` 下产生并 stop-gradient。不能改成最后层、EOS、整句平均或另一个 text encoder 后仍称为本协议。

target cache 需要绑定模型 revision、prompt、tokenizer、layer、value span、atom identity 和向量摘要。cache 路径本身可适配。

## 6. Semantic atom head 与 loss

head 为一个 train-only field-query cross-attention readout：field query 只读取该 atom 声明的 evidence frames 对应的 projected visual tokens，输出与 LLM hidden size 相同的归一化向量。

单 atom loss：

\[
L_{sem}=1-\cos(\hat e_{atom},\operatorname{stopgrad}(e_{text}))
\]

两个 suite recipe：

| suite recipe | 生成 loss | semantic loss |
|---|---:|---:|
| `common.global16_reference` | 1.0 | 0 |
| `j65.semantic_embedding` | 1.0 | 0.25 |

本包明确不加入 ITC、ITM、latent reconstruction 或整句 embedding loss。semantic head 在 alignment 完成后丢弃，不得写入 projector artifact 或进入 rule SFT。

## 7. 训练与评分

alignment 与 rule SFT 完整执行 shared suite 注册预算。V-JEPA 与 LLM base 始终冻结；alignment 更新 projector 与 treatment 临时 head；下游冻结 projector，只训练注册 LoRA。窄 backend 必须逐批消费 core 提供的 prompt、schedule、loss reduction 与权重，不能重排、重采样或另定分母；最终 checkpoint metadata 与 identity 由 core 根据现场权重文件生成，不能由 backend 自报。

主对比：

```text
j65.semantic_embedding - common.global16_reference
```

主指标是 `root_macro_single_factor_edge_exact`。规则四候选评分只覆盖两个值 span，字段内均值后各占0.5。三个 seed 在 root 内聚合，再以 root 为单位做配对bootstrap。

semantic atom cosine、逐 field cosine 和预测方差是诊断，不是替代终点。尤其要检查预测是否塌缩成少数 field prototype；cosine 高但规则不升，只能说明 auxiliary head 拟合了注册 embedding，不能说明 LLM 会利用 soft tokens。

## 8. 结果解释

- 主指标提升：支持该 field-level semantic auxiliary 有实践收益；
- cosine 提升而规则不动：语义 target 与最终规则使用之间仍有断层；
- cosine 与预测方差同时塌缩：不能把表面相似度称为保留细节；
- treatment 变差：当前语义空间或loss权重干扰生成/规则目标；
- CI 跨零：证据不足，不写成等价，也不按中间结果续训。

本实验不能证明 projector 保留全部 JEPA 信息、continuous embedding 优于所有生成目标、JEPA 优于其他 encoder，或系统具备规划与 ARC-AGI-3 能力。

## 9. 有效性失败与普通负结果

必须停止修复：split/confirmation 泄漏；配对 arm 初始化、visible input、顺序或预算不同；target 使用错误模型/layer/span；梯度进入 frozen target/LLM；atom 无 evidence indices；hidden rule 值进入 alignment；semantic head 进入 rule checkpoint；偷偷加入 ITC/ITM/reconstruction；缺 root/seed；非有限计算；规则评分不再因子均衡。

普通负结果：低准确率、semantic cosine 低、表示塌缩、treatment 变差、某个 OOD 层差或 CI 跨零。不得以这些结果提前停止或删样本。

## 10. 服务器适配边界

不可改变：研究问题、common reference、atom schema、target model/layer/span、stop-gradient、loss权重、两阶段预算、三个seed、confirmation隔离和评分。

可以适配：依赖和模型加载API、cache/输出路径、单/多卡、FSDP/DeepSpeed/Slurm、attention backend、microbatch、梯度累积、worker、混合精度和等价batch实现。环境差异记录即可，不要求特定GPU、绝对路径或clean Git。
