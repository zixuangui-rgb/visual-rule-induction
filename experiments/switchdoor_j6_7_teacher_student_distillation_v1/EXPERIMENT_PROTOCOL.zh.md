# SwitchDoor J6.7：高带宽teacher与16-token student蒸馏协议

## 1. 研究问题

本实验同时回答两个预注册问题：

1. 保留每帧49个JEPA token的高带宽路径是否优于global16 baseline？
2. 在相同16-token推理接口下，teacher蒸馏是否优于未蒸馏baseline？

第一问定位49→16压缩是否构成当前瓶颈；第二问检验能否在不增加student推理带宽
的情况下转移teacher信号。

## 2. 输入与三个arm

所有输入均来自8–11帧真实RGB经冻结V-JEPA得到的observed `[49,768]` latent；
模型不接收RGB、结构化observer/probe、predicted latent、规则ID或gold状态。
共享core在host侧用frame identity加载latent；模型可见的历史元数据只有局部
`frame_indices`、逐帧`incoming_actions`和公开`question`。record/root/split、文件名与
frame identity不得tokenize。gold可观测描述、候选及value span是host侧监督合同，只能
作为相应teacher-forcing completion或候选评分对象，不能拼进公开问题或另造提示。

| arm | 每帧LLM soft tokens | 训练目标 |
|---|---:|---|
| `global16_baseline` | 16 | 公共可观测语义对齐 |
| `direct49_teacher` | 49 | 相同可观测语义对齐 |
| `global16_distilled_student` | 16 | 相同对齐 + teacher蒸馏 |

global16 baseline绑定suite registry中三个seed的`common.global16_reference`，不在
本包重训；student从与该公共对照逐seed相同的raw global16初始化开始。direct49使用相同
frozen encoder、LLM、时间/action编码、数据顺序和训练预算，但其per-patch lift因
架构不同不能共享projector权重；该差异正是高带宽系统比较的一部分。两轮alignment
结束后，三个projector全部冻结，各自在相同raw LLM上只训练rank-16 LoRA完成五轮
因子均衡规则SFT。

## 3. direct49 teacher

每帧：

```text
raw [49,768] latent
→ learned 7×7 patch position + LayerNorm
→ shared two-layer MLP to D_llm + output LayerNorm
→ 49 ordered soft tokens
→ same time/incoming-action encoding
```

不进行query resampling或49→16压缩。每个seed的teacher先完成两轮公共可观测语义
对齐并冻结；该**alignment checkpoint**给同seed student提供训练目标。其后teacher
arm也冻结projector并独立训练rank-16规则LoRA。teacher不得在规则训练或confirmation
上产生student蒸馏target。

## 4. student的可观测语义蒸馏

student与baseline架构、raw初始化、公开对齐数据、data order、优化器和训练步数相同。
对每条**公共broad-alignment可观测任务**，在teacher-forcing的相同gold可观测答案上
计算。隐藏规则JSON、规则候选或rule ID不得进入本阶段。

### 4.1 可观测候选答案KL

候选集固定为gold完整可观测描述，加上对每个semantic atom逐一枚举的全部注册
single-atom alternatives。它不是所有字段值的Cartesian积；KL的结论只覆盖这个
预注册困难候选集。使用共享core相同的value-only candidate scoring构造
teacher/student logits。温度固定`T=2`并乘`T²`，teacher logits stop-gradient。
候选不能包含隐藏规则值，也不能根据teacher分数临时挑negative。
不同可观测题的候选数可以不同；同batch只为张量形状补齐，padding位置必须在teacher/
student softmax与KL中同时mask掉，每题至少保留gold和一个注册替换。
先计算每条记录的KL，再严格使用共享core给出的root/family配平权重归约，不能对原始
batch行直接做未加权平均。

### 4.2 答案值hidden对齐

从teacher和student最后一层、LM head之前的hidden state中，只提取gold可观测答案
的注册语义值span。每个span内部token取均值；同一记录内各span等权平均，再使用
共享core的root/family配平权重归约cosine distance。prompt、键名和JSON标点不进入
蒸馏。

总student alignment loss：

\[
L_{student}=L_{observable\_alignment}+1.0L_{candidate\_KL}+0.1L_{hidden}.
\]

本包禁止latent/RGB重构、teacher参数更新、student读取teacher token或将teacher
输出拼进LLM输入。蒸馏只发生在两轮alignment loss中；五轮规则SFT不再使用teacher，
并与其他arm一样冻结projector、只训练相同rank-16 LoRA。
student final checkpoint的method metadata必须明确声明teacher连接未导出、且在规则
SFT/推理中不活跃；plugin在训练结束与评估加载前现场复核该声明。

## 5. 训练与confirmation

共享数据为2048/256/512 roots；confirmation含四个128-root泛化层。三个arm均用
配对seed 2026081601、2026081602、2026081603，完成两轮对齐和五轮规则SFT。

每个seed顺序是：对齐并冻结teacher projector；从共同raw global16起点分别对齐
baseline和student；丢弃蒸馏连接；冻结全部projector；三个arm分别从相同raw LLM
初始化rank-16 LoRA并完成规则SFT。teacher指标无论高低，student都按协议完成；
不存在teacher qualification硬阈值。所有arm和seed冻结后才共同打开confirmation。

teacher的`training_receipt.json`必须指向实际alignment checkpoint及内容identity，并绑定suite config、
data/latent、完整公开alignment records、alignment prompt、tokenizer和LLM身份。student
开始前现场重新哈希checkpoint并重算前三类输入identity，再与当前执行身份逐项匹配；
不能只信receipt中的64位字符串。student最终receipt必须保存所用teacher checkpoint
identity与完整binding，确保结果可追溯。

## 6. 主比较与解释

主比较：

```text
global16_distilled_student - global16_baseline
```

主指标为`root_macro_single_factor_edge_exact`。辅助比较：

- `direct49_teacher - global16_baseline`：高带宽系统差；
- `global16_distilled_student - direct49_teacher`：剩余压缩/蒸馏差；
- observable candidate KL、observable-value hidden cosine、mapping/response exact及
  四个OOD层。

三个seed先在root内平均，再进行root macro与配对bootstrap。

- teacher强、student提升：支持高带宽teacher对16-token student有实践价值；
- teacher强、student不升：瓶颈在蒸馏目标或student容量，不能说高带宽无用；
- teacher不强：当前证据不支持把失败主要归因于49→16，但student结果仍完整报告；
- student提升而teacher端到端不高：只能报告蒸馏正则收益，不能声称复制teacher能力。

本实验不能证明JEPA优于其他encoder，也不能外推到控制、ARC-AGI-3或一般视觉语言
蒸馏。

## 7. 有效性失败与适配边界

数据泄漏/split重叠、teacher与student seed错配、global16起点或data order不配对、
teacher未冻结、蒸馏使用规则标签/规则候选/confirmation、projector在规则SFT继续
更新、加入重构、样本静默移出分母或非有限loss属于有效性失败。teacher弱、student
弱、某层OOD下降或区间跨零只是结果。

服务器可适配依赖、路径、GPU拓扑、并行、精度、batch与等价缓存teacher targets的
实现；缓存必须绑定teacher checkpoint、训练样本身份和tokenizer/答案span合同。
