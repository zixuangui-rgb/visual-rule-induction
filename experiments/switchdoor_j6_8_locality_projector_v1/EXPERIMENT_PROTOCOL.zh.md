# SwitchDoor J6.8：局部信息保持型projector实验协议

## 1. 唯一问题

在相同的16-token容量、可训练参数量、数据和优化预算下，将16个自由全局query改为
有序4×4空间query并施加软局部attention bias，是否提高未见root上的隐藏规则恢复，
尤其是`switch_mapping`？

本轮不增加token数、不改encoder、不加入重构/对比/蒸馏目标，也不引入额外temporal
或global mixer；因此正式差值只对应本协议的局部空间归纳偏置流程。

## 2. 输入与固定项

```text
8–11张真实帧 → frozen V-JEPA → observed [49,768]/frame
→ global16或local16 → time/incoming-action
→ LLM soft prefix → 两字段规则JSON
```

规则输入禁止RGB、结构化observer/probe、predicted latent、规则ID、坐标标签、root或
split标识。两臂共享root、latent、prompt、data order、初始化seed、对齐任务、两轮对齐
与五轮规则SFT。对齐后projector冻结；规则阶段只训练相同rank-16 LoRA。

## 3. 两个arm

### 3.1 `global16_reference`

直接绑定suite registry中三个seed的`common.global16_reference` checkpoint，不在本包
重复训练。该公共对照由16个自由learned query对全部49个patch做cross-attention，
再经相同MLP映射到LLM宽度。

### 3.2 `local16_soft_grid`

输入49个token按V-JEPA 7×7 pooling顺序还原为网格：

1. 保留与global16逐参数配对的16个learned query，不添加pooling支路；
2. 按row-major把query绑定到固定4×4归一化坐标；
3. query仍对全部49个patch做cross-attention；
4. attention logits仅增加固定二维高斯距离bias；
5. 经过与global16完全相同的residual、MLP和output norm。

归一化网格坐标下：

\[
b_{ij}=-\frac{\lVert p_i-p_j\rVert^2}{2\sigma^2},\quad \sigma=1/3.
\]

这是软偏置，不是硬window；每个query仍能读取全部patch。不能把7×7 latent位置宣称
为游戏地图格子，4×4也不是对象slot。

## 4. 参数与初始化配对

两臂必须具有完全相同的可训练参数名称、shape和数量。locality bias与grid坐标是固定
buffer，不计可训练参数；禁止额外pooling、mixer、卷积、MLP或head。

同一seed先建立global16 raw初始化，再把所有同名可训练参数逐一复制给local16；只有
固定bias不同。把该bias数值设为0时，两臂在相同参数和输入上的pre-time/action输出
必须数值一致。运行receipt必须记录参数总数、逐参数shape一致性和raw初始化配对结果。

## 5. 数据与训练

共享合同固定2048/256/512 roots，confirmation四层各128 roots。两臂使用配对seed
2026081601、2026081602、2026081603：

```text
相同raw参数 → 2轮公共可观测语义对齐
→ 分别冻结各自projector
→ 相同raw LLM上的rank-16 LoRA做5轮因子均衡规则SFT
→ 全部checkpoint冻结后共同打开confirmation
```

准确率低或local16变差不触发早停。

## 6. 指标和结论

主比较：`local16_soft_grid - global16_reference`；主指标为
`root_macro_single_factor_edge_exact`。辅助报告full-rule、mapping、response、四个
OOD层、预测分布，以及仅作机制诊断的attention locality mass、16-token pairwise
cosine。

locality mass只作为local16实现检查：对每个有固定4×4坐标的query，汇总其对归一化
欧氏距离不超过`σ=1/3`的7×7 patch的attention概率，再依次平均head、query、frame和
root；不把无固定空间身份的global16 query强行排列后做该比较。pairwise cosine在
pre-time/action的16个base token上计算每帧全部非对角token对的均值，再按root聚合。
两项诊断均不得进入模型输入、训练loss、arm选择或主结论；诊断改善但规则不升不能
称LLM更会推理。

- mapping和主指标共同上升：支持局部归纳偏置缓解空间身份损失；
- mapping升、主指标不升：只支持字段级收益；
- locality诊断改善而端到端不升：只说明预期归纳偏置确实改变了attention/表示；
- 两臂都差：不能证明16-token容量不足，也不能证明JEPA无空间信息。

## 7. 有效性失败与服务器适配

split/标签泄漏、两臂参数量不等、额外mixer/head、硬局部遮罩、起点或data order不
配对、projector在规则SFT继续更新、不同LoRA recipe、confirmation提前参与调整、
样本静默删减或非有限loss属于有效性失败。性能差或区间跨零只是结果。

服务器可调整依赖、路径、GPU拓扑、精度、batch、并行和等价高效attention实现；
必须数值保持“全49可见+固定二维bias”的语义并记录适配。
