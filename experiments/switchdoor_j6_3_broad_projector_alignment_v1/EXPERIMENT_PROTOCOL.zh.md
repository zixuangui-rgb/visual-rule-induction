# J6.3 广泛 projector 对齐实验协议

## 1. 研究问题与最小主张

唯一主问题是：在冻结同一个 V-JEPA encoder、使用同一个 16-token projector 初始化、相同可见 latent、相同 root/example 暴露和相同 optimizer-update 日程时，`broad_alignment` 相对 `narrow_continue` 是否提高后续隐藏规则恢复的 root-macro 因果一致性？

本实验可以比较两种 projector 预训练程序的实践效果。broad target 通常更长，因此实际 target-token 暴露和 FLOPs 不会被伪称为完全相等；代码会记录两臂的 target-token 数。它不能单独证明每一种广泛任务的因果贡献，也不能把 supervised recoverability 解释成互信息或无损编码。

## 2. 固定组件与可训练组件

每帧 observed latent 为 `[49,768]`。projector 使用 16 个 learned queries 做 cross-attention resampling，再通过 MLP 映射到 LLM hidden width；每帧加入固定正弦时间编码和产生该帧的 incoming-action embedding。

对齐阶段：JEPA 和 LLM 冻结，仅 projector 训练。规则 SFT：projector 冻结，LLM base 冻结，仅语言主干 rank-16 LoRA 训练。这样主比较不混入 projector 在下游阶段继续漂移的差异。

## 3. 两臂与配对

每一个 alignment `pair_id` 在两臂中共享：root、rule、frame IDs、action sequence、问题位置、初始 projector、seed、batch 顺序、optimizer step 数与 effective batch。问题文字和回答目标按 alignment program 有意改变：

- narrow：被询问帧的 `agent_on_switch`、红门状态、蓝门状态。
- broad：同一可见材料对应的场景、原子、空间、变化或历史答案。

训练样本的 system/user prompt 可以因任务说明而不同，但不得泄漏 split、root、rule、gold state、答案、文件名、路径或 scorer 元数据。

## 4. 广泛对齐任务

每条 root-rule episode 固定派生九个样本：

| family | 数量 | 可见证据 | 目标 |
|---|---:|---|---|
| scene_description | 1 | 一帧 | 可见场景的 canonical JSON |
| atomic_state | 3 | 一帧 | 单个可见状态或静态物体属性 |
| spatial_relation | 2 | 一帧 | 两个对象的相对方向或曼哈顿距离 |
| transition | 2 | 相邻两帧和真实动作 | 一条变化与一条 no-op 的 canonical JSON |
| history_summary | 1 | 完整有序历史和动作 | 可见变化步骤与最终状态摘要 |

全部答案由冻结环境重放现场生成。隐藏 `C0-C3` 和两字段规则从不出现在对齐 target 中。

为了避免长 JSON 或高频 family 主导训练，每个样本先对目标 token 求均值，随后按 root 与 family 反频率加权；A/B 权重与 optimizer step 数一致。

## 5. 数据划分

正式规模为 2048/256/512 train/dev/confirmation roots。confirmation 含 IID、layout-OOD、action-OOD、combined-OOD 各 128 roots。每个 root 含 C0-C3 完整反事实 quartet；同 root 的布局、轨迹、帧、派生 QA 与增强不得跨 split。沿用上游 root/orbit/PNG 隔离审计。

dev 只用于过程观察和故障诊断，不做 arm、epoch、学习率或架构选择。训练配方事前固定。confirmation 在六个 arm×seed 下游 checkpoint 全部冻结后首次执行，且只执行一次完整面板。

这里的“confirmation”首先表示 J6.3 训练与选择没有使用。若复用了已经被旧实验查看的上游面板，不得称为全项目意义上的 fresh confirmation；正式报告必须如实标为 held-out follow-up。协议冻结后新生成且与旧 registry 隔离的面板提供更强证据。

## 6. 训练

### 6.1 projector alignment

两臂均运行 2 epochs，AdamW，projector LR `1e-4`，effective batch 64。每个 paired seed 必须从同一 16-token initial projector artifact 开始。JEPA 与 LLM 不更新。

### 6.2 rule SFT

每个 aligned projector 冻结后运行相同 3-epoch LoRA SFT。输入完整 observed latent history与真实动作，输出两字段 canonical rule JSON。mapping 和 response 的判别 value token 各占一半语义 loss；固定 JSON 壳不能支配优化目标。

主评估不依赖自由生成，而对四个合法规则候选计算长度归一化条件 log-likelihood，确定性取最大值。

## 7. 指标与统计

主指标为 `root_macro_single_factor_edge_exact`：在同 root 内，mapping 与 response 的单因素反事实边只有两端规则都完整正确才通过，再先在 root 内聚合 seed/rule/edge，最后跨 512 roots 求平均。

主对比是 `broad_alignment - narrow_continue`。使用 paired root bootstrap 5000 次报告绝对差和 95% CI；同时分别报告四个 confirmation stratum 的点估计和主指标区间。seed、四条 rule、九类派生样本都不是独立样本。

次指标：full-rule、两个字段、四类混淆、broad family macro、minimal-pair consistency。recoverability diagnostic 对 raw JEPA tokens 与 projector 的 49→16 base tokens 使用同一 hidden width、四 query attention readout 和相同字段 heads；由于输入维度不同，首层参数量并不完全相等。它只测四个注册动态状态字段的受监督可恢复性，不覆盖原图全部信息，也不等于信息论意义上的损失。

## 8. 有效性与非门控

下列情况使对应正式运行无效：跨 split root/PNG 重叠、A/B 可见输入或预算不匹配、同 seed 初始 projector 不同、confirmation 被训练或选择看到、私有标签进入输入、缺失注册 root/rule、错误组件身份、非有限训练或 candidate score。

低分、负效应、类别塌缩、CI 跨 0 或 broad 不如 narrow 都不是无效性，也不得触发性能早停。

## 9. 结论边界

本实验只测试 frozen observed V-JEPA latent 经当前 bridge 接入固定 LLM 的 projector 预训练方式。它不比较 RGB 或其他视觉 encoder，不使用 predictor，不训练策略，不验证规划，也不实施 EM/BoLT。若 broad 胜出，下一步才考虑在保留显式规则输出的前提下研究更开放的视觉域或联合微调。
