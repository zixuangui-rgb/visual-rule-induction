# SwitchDoor J6.6：JEPA latent 重构正则实验协议

## 1. 唯一研究问题

在冻结 V-JEPA 的真实 observed latent 经 global16 projector 接入 LLM 的固定主线中，
仅在 projector 对齐阶段加入训练期 latent 重构正则，是否提高未见 root 上两项隐藏
规则的恢复能力？

本实验不比较 encoder，不引入 predicted latent、结构化 observer、RGB 输入或策略
rollout，也不声称重构质量等价于 LLM 可读性。

## 2. 固定主线

模型实际接收：

```text
8–11张RGB历史 → frozen V-JEPA → observed [49,768]/frame
→ global16 projector → time/incoming-action encoding
→ LLM soft prefix → {switch_mapping, door_response}
```

规则阶段不得输入 RGB、结构化状态、probe/observer 文本、规则 ID、split/root ID、
gold label 或 predictor 输出。两臂使用共享合同中的同一数据、LLM、projector、LoRA、
prompt、优化器、data order、候选评分和确认集。

## 3. 两个正式 arm

| arm | 对齐目标 | 规则 SFT |
|---|---|---|
| `alignment_only` | 公共可观测语义对齐 | 公共五轮因子均衡 SFT |
| `alignment_plus_latent_reconstruction` | 相同对齐 + latent 重构 | 完全相同 |

`alignment_only`直接绑定suite registry中三个seed的
`common.global16_reference` checkpoint，不在本包重复训练；重构臂从与该公共对照
逐seed相同的raw global16初始化开始，使用相同root顺序和完整预算。新增decoder与
重构loss是唯一变化。

## 4. 重构接口与损失

对每一帧，projector 必须同时返回：

- `base_tokens [B,16,D_llm]`：尚未加入时间和 incoming action；
- `conditioned_tokens [B,16,D_llm]`：送入 LLM 的正式 token。

训练期 decoder 的唯一输入是 `base_tokens`：

```text
[B,16,D_llm]
→ projection to 768
→ 49个固定输出query cross-attend 16个token
→ [B,49,768]
```

目标是同一帧未经 projector 修改的原始 observed JEPA latent。禁止 RGB 重构、
target-to-decoder skip、patch identity 拷贝、time/action 输入或从标签构造 decoder
输入。target 必须 stop-gradient。

预测与目标均沿最后一维做无参数 LayerNorm 后计算：

\[
L_{recon}=0.5\,MSE(\hat Z_n,Z_n)
+0.5\,[1-\operatorname{cos}(\hat Z_n,Z_n)]
\]

总对齐损失固定为：

\[
L=L_{alignment}+0.1L_{recon}.
\]

先在每条alignment记录内部平均其历史帧的重构loss，再使用共享core给出的root/family
配平权重归约；不能把不同历史长度展开后直接做未加权frame mean。

decoder 仅在两轮对齐中训练；进入规则 SFT 前必须删除且不得保存为推理依赖。
此时两臂的 projector 均冻结，规则 SFT 只训练相同的 rank-16 LoRA，不再计算重构
loss。
alignment artifact可以为复现/恢复训练保存decoder，但其method metadata必须声明该
组件不导出到规则SFT或推理。final artifact的逐weight-file角色manifest只能覆盖
`projector`与`rank16_lora`，不得出现或漏报`reconstruction_decoder`；plugin会在训练
结束及评估加载前现场复核。

## 5. 数据、训练与信息隔离

公共合同固定 train/dev/confirmation 为 2048/256/512 roots，confirmation 包含
IID、layout-OOD、action-OOD、combined-OOD 四个等大的 128-root 层。独立单位是
`root_family_id`；每个 root 的 C0–C3 四条反事实历史保持布局、初态和规则无关动作
脚本一致。

两臂分别用配对 seed 2026081601、2026081602、2026081603 完成两轮对齐和五轮规则
SFT。不按中间
分数早停，不挑最好 seed。所有正式 checkpoint 冻结后，才共同打开一次
confirmation。

## 6. 指标和主比较

主比较：

```text
alignment_plus_latent_reconstruction - alignment_only
```

主指标是 `root_macro_single_factor_edge_exact`。辅助指标包括 full-rule exact、
mapping exact、door-response exact、四种泛化层、预测分布，以及 decoder 的
normalized MSE、mean cosine 和全数据集聚合的 variance-normalized R²。R² 的
SSE、target sum、target squared sum 与元素数先逐batch累积，再统一计算，不能把
batch R²直接平均。重构指标只作机制诊断。

三个 seed 先在同一 root 内平均，再做 root macro 和 5000 次配对 root bootstrap；
不得把 `3 × roots` 当作额外独立样本。

## 7. 允许与禁止的结论

- 规则指标提高且区间支持正差：支持“本协议的弱 latent 重构正则有实践收益”；
- 重构提高但规则不动：说明信息可重构不等于 LLM 可读；
- 规则提高但重构诊断不提高：只能称联合训练的正则化收益；
- 负结果不能证明16 token没有容量，也不能证明JEPA无用；
- 高重构 R² 不能称作无损压缩、互信息完整保留或通用世界模型能力。

## 8. 有效性失败与普通负结果

必须停止修复：输入/标签泄漏；split 重叠；两臂初始化、数据顺序、公共 loss 或训练
预算不配对；decoder 读取 time/action、RGB 或 target skip；规则 SFT 后仍依赖
decoder；V-JEPA/LLM base 被更新；confirmation 提前参与选择；缺失样本被移出
分母；loss 非有限。

准确率低、重构差、重构臂变差、某OOD层下降或区间跨零均是有效结果，不是硬门。

## 9. 服务器适配边界

服务器可调整依赖、路径、缓存、单卡/多卡、FSDP/DeepSpeed、精度、microbatch、
梯度累积与等价高效实现，并记录实际环境。不得改变研究问题、arm、root身份、配对
关系、decoder信息边界、损失权重、训练轮数、确认集隔离和评分分母。
