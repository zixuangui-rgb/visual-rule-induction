# 历史实验协议（非当前服务器入口）

> 当前模型无关实验位于
> `experiments/switchdoor_rgb_model_confirmation_v1/EXPERIMENT_PROTOCOL.zh.md`。
> 本文件仅为历史基线记录，不得作为当前 runtime、模型选择或评分合同。

# Qwen3.5-9B 动态视觉隐藏规则裸测与 LoRA 基线

本文件说明实验为什么做、比较什么、怎样产生可解释的结论。
`config/experiment.json` 是所有数字、枚举、随机种子和模型设置的机器可读唯一
事实源；若文档摘要与配置不一致，以配置为准并先修正文档或配置后再运行。

## 1. 背景与本轮位置

长期项目希望模型能从一段环境交互中推断出背后的生成规则，并最终把规则用于
预测和行动。上一阶段的静态实验比较了不同图片表示和视觉说明。实验负责人
报告 `r896__salient__operational` 的 `full exact` 达到 88.9%，且在所比较
组合中最高；因此本轮在开始动态实验前固定使用该接口。

本轮向前走一步，但仍保持问题足够小：

> 给模型一串按时间排列的 RGB 帧和动作，它能否推断出产生这些变化的两个
> 隐藏规则参数？只训练语言主干上的 LoRA，是否比完全不训练更好？

这是一项“系统辨识/规则读出”基线，不是最终世界模型。本轮不引入 JEPA，
原因不是已经证明 JEPA 无用，而是先测清 Qwen 原生视觉接口加语言侧适配能做到
什么。只有基线和失败位置清楚后，才有理由判断是否需要 JEPA 或其他视觉表示。

## 2. 唯一主要问题

主要比较为：

```text
Qwen3.5-9B + language-side LoRA + thinking-off
减去
同一 Qwen3.5-9B 裸模型 + thinking-off
```

两者必须使用相同的模型 revision、视觉 profile、题目、prompt、图片顺序、
解码方式、输出 parser 和评分分母。主终点是
`final_combined_ood` 上的严格规则 exact match。

另跑裸模型的原生 thinking-on 作为参考工作点。它采用采样而不是 greedy，
因此不是只改变一个变量的纯 thinking 因果消融，也不参与 LoRA 效果的主比较。

## 3. 环境和隐藏规则

Switch-Door 是一个确定性的 7×7 网格环境：

- 红、蓝两个开关；
- 红、蓝两扇门；
- 黄色菱形 agent；
- 移动动作和 `INTERACT`；
- 撞墙、越界或撞关闭的门时不移动；
- `INTERACT` 只作用于 agent 当前脚下的开关。

隐藏规则包含两个二值字段：

1. `switch_mapping`
   - `same_color`：开关控制同色门；
   - `cross_color`：开关控制另一颜色的门。
2. `door_response`
   - `open_only`：交互能打开门，但不会把已打开的门关上；
   - `toggle`：每次交互都翻转门的开关状态。

两字段笛卡尔积形成 C0–C3 四种规则。C0–C3 只是数据内部的分析标签，模型必须
输出有语义的两个字段，不得输出配置编号。

## 4. 一个样本和一个独立单位分别是什么

一条 episode 包含：

```text
Frame 0
Action 1
Frame 1
...
Action T
Frame T
```

动作与前后帧严格对齐。模型只看到 RGB、动作名和任务说明，看不到 episode ID、
group ID、文件名、符号状态、规则标签或 private probes。

一个 `scenario_group` 固定地图、agent 起点、动作模板和所有无关因素，再分别
用 C0、C1、C2、C3 执行，产生四条 episode。因此：

- 一个 group 是一个真正的独立数据单位；
- 四条规则是同一 group 内的配对观测；
- 多个帧、control 或 probe 都不是新的独立样本；
- 三个 LoRA seed 是训练随机性的重复，不会把测试样本量乘三。

代码使用 `root_family_id` 保存这个最大共享生成祖先。划分、对照和 bootstrap
都必须尊重它。

## 5. 数据为何可解且没有明显捷径

### 5.1 证据构造

每条 history 都在两个开关上产生交互：

- 第一次交互显示哪个颜色的门受控制，提供 mapping 证据；
- 同一开关的重复交互显示门是保持打开还是再次关闭，提供 response 证据；
- 每个开关位置还包含一次撞墙移动的 no-op，令模型必须区分 `INTERACT` 与
  无效移动；
- 开关间移动一格或两格，形成预先定义的 layout family。

训练动作模板使用 1 次或 3 次交互；action OOD 使用训练中未出现的 5 次交互。
所有次数均为奇数，所以同一 group 的四条规则最终都得到相同 agent 位置和两扇
打开的门。这样末帧不能直接泄漏答案。

### 5.2 数据审计

正式数据生成后必须逐 group 验证：

- C0–C3 各一次，规则严格均衡；
- scorer 的两字段 target 与 `rule_config_id`、executor 真值一致，train
  target 还要逐条与 scorer 一致；
- executor 重放与保存状态完全相同；
- 每条 history 在四个候选规则中只有一个兼容规则；
- 四条规则产生的 RGB history 也两两不同；
- mapping 和 response 都至少有一个可见反事实证据；
- agent 覆盖开关时仍留下足够颜色 halo；
- 门的 open/closed 像素表示符合选定 renderer；
- 同一 group 四条 episode 的末状态和末帧 PNG 完全相同；
- 模型可见输入中没有标签、C0–C3、符号状态或私有 probe；
- private probe 的答案由 executor 现场重算，并完整覆盖
  `2 个开关 × 4 种门状态`；
- train/dev/各 final 的 root、group、layout 和 public-history hash 不重叠；
- scorer label 与推理输出保存同一份公开输入 payload SHA-256，防止把相同
  episode ID 下的 normal 输出错配给 blank、cross 等条件；prompt 文件不在
  这个 payload 中，因此配置预注册并在运行时复核整个 prompt bundle 的
  SHA-256；
- 每条正式预测同时保留原始 generation 和解析输入；评分前重新执行冻结的
  thinking-on/off answer extraction，并拒绝二者不一致，不能通过事后改写
  `answer_text` 修分；
- 每次训练或推理前重新计算所有 PNG bytes 的 SHA-256，并要求它等于内容寻址
  文件名；不能只相信早先的数据审计或路径字符串；
- 处理器实际收到的图片数等于 manifest 声明的帧数。
- `audit-data --expect-formal` 把全部 public、scorer、group 和 train-target
  manifest 的 SHA-256 写入 audit receipt；训练与正式评分会现场复核整个
  registry。controls、rule-use 和 retention 生成后各自保存派生 receipt。

其中任何一项失败都会使问题本身不可回答，属于可以停止并修复的数据或接口
错误。模型分数低、恒猜或格式错误多是实验结果，不能作为停止后续运行的理由。

## 6. 数据划分

正式规模由配置文件定义。摘要如下：

| split | group | episode | 唯一用途 |
|---|---:|---:|---|
| calibration | 64 | 256 | 调通完整管线，不选择方案 |
| train | 4096 | 16384 | LoRA 拟合 |
| dev | 256 | 1024 | 选择 LoRA 配方和 epoch |
| final_iid | 256 | 1024 | 新地图实例、同分布诊断 |
| final_layout_ood | 256 | 1024 | 两格开关布局，同时路径多一步 |
| final_action_ood | 256 | 1024 | 未见的 5 次交互模板 |
| final_combined_ood | 512 | 2048 | 同时变化布局和动作，主终点 |

这里的 OOD 只指地图布局和动作模板发生预注册变化。由于网格中两开关从相邻变为
相距两格时，最短移动路径也会多一步，`final_layout_ood` 是
“布局 + 路径长度”联合变化，不能把差异单独归因于布局。模型在训练中见过全部
四种规则，所以也不得称作“未见规则 OOD”或“组合规则泛化”。

所有 final split 在训练前生成并冻结，彼此不共享底层场景。final 结果不能用于
修改 prompt、视觉 profile、LoRA 配方、epoch 或 checkpoint。若看过任一 final
后进行了这些修改，后续运行属于新协议。

## 7. 冻结视觉接口

本包不重新搜索图片和 prompt，唯一视觉 condition 已写进配置：

```text
condition  = r896__salient__operational
resolution = 896
renderer   = salient
prompt     = operational
```

选择依据是实验负责人在动态实验开始前提供的上游结果：该 condition 的
`full exact=88.9%`（按一位小数汇报），且为所比较组合中的最高值。本机包没有
上游原始 `scores.json`，因此配置如实标记
`source_artifact_in_package=false` 和“未在本包复算”。这里的“最高”是已报告
的观察结果，不自动等于经过正式检验的统计显著性。
88.9% 衡量的是上游静态单帧状态读取，不是本轮动态 history 规则推断性能。
视觉接口又是在同一合成任务族上选出的，因此它属于模型特定的前置接口调优；
本轮不估计这种接口选择对新任务族的泛化收益。由于上游 artifact 不在包内，
本包也不能独立核验上游场景与本轮动态场景是否完全无重合。

这是动态实验的固定前提，不是本轮待优化变量。服务器不得根据 calibration、
dev、final、裸测或 LoRA 分数改回其他分辨率、renderer 或 prompt。若要比较
其他视觉接口，应建立新协议；不能与本协议的运行混用。
上游的组合分数只支持选择整个 condition，不能把优势分别归因于 896 分辨率、
salient renderer 或 operational prompt 中的任一单独因素。

动态 prompt 中与状态识别有关的句子从对应的 operational condition 忠实迁移；
只删除旧的单帧输出 schema，增加“逐帧应用”的中性桥接，再接本轮共享的规则
语义与 JSON 要求。为了避免默认类别偏置，prompt 不提供任何完整合法答案示例。

## 8. 裸测

### 8.1 匹配裸测

- base checkpoint 完全冻结；
- thinking-off；
- greedy，单 beam；
- 无工具、无重试、每题新上下文；
- 最多 64 个答案 token；
- 严格解析一个两字段 JSON。

这是 LoRA 主比较的唯一 bare baseline。

### 8.2 thinking-on 参考

同一裸模型在同一 final 数据上使用模型原生 thinking-on 和配置中冻结的官方
推荐采样参数，运行三个推理 seed。保存完整 reasoning 原文，但只解析最终答案
区段。三个 seed 全部报告，不挑最好 seed。

thinking-on 不参与 visual profile、LoRA recipe、epoch 或模型选择。
配置中的 2048 reasoning + 64 answer 是名义预算拆分；当前生成 API 只执行一个
`max_new_tokens=2112` 总上限，并不硬性预留最后 64 token。报告中不得把它写成
两个分别强制的截断器。

## 9. LoRA 训练

本轮从已有的 Qwen3.5-9B 预训练权重继续训练，不从零预训练。

训练输入只有正常 RGB history 和动作，目标只有 canonical rule JSON。损失只
覆盖 assistant completion token。没有 CoT 教师、next-state loss、多任务 loss
或自生成伪标签。

冻结：

- vision encoder；
- 视觉 connector/projector；
- token embedding；
- `lm_head`；
- 除 LoRA 参数外的全部原模型参数。

LoRA 只挂到语言 backbone 的线性层。因为服务器所装 Transformers/模型实现的
真实模块名可能变化，参考代码发现实际模块并输出清单；服务器执行者可以修复
发现逻辑，但不得把 vision、connector、embedding 或输出头变为可训练。训练前
和保存后都要报告 trainable parameter 清单。推理产物还要记录 PEFT config 与
adapter 权重的 SHA-256；三个最终 seed 不得复用同一 adapter artifact。
同时保存 processor-interface SHA-256，覆盖 image processor、tokenizer
vocabulary、special tokens 和 chat template，而不只是图片 resize 参数；另
保存 base model config SHA-256。训练、dev 推理和 final 推理必须匹配这两项。
loader/library/placement 另记环境 SHA-256；同一 run 内不得混用，不同 run 若
因部署拓扑不同而变化则在报告中披露。
每个训练使用全新输出目录，防止旧 adapter 被新的 setup 文件重标注。服务器若
要实现显式 resume，必须先校验旧 setup、权重、optimizer/scheduler、global
step 和数据顺序身份；不能依赖当前参考 CLI 的隐式覆盖行为。
在第一个优化器 step 前，必须实际调用 Trainer 将使用的 collator，核对首个
batch 的图片数等于该 history 帧数、prompt token 均位于 completion 前的 mask
区段、collator 的 masked token 前缀逐 token 等于正式 thinking-off 推理前缀
（包括 Qwen 模板生成的空 think 区段），监督后缀逐 token 等于 canonical JSON
及模板终止符，并且 `image_grid_thw` 与 `pixel_values` 的数量、内容和顺序都与
正式推理预处理一致。仅检查 manifest 中有多少路径不算完成这项验证。
构造 Trainer 后还要读取其实际 resolved arguments，逐项核对学习率、epoch、
有效 batch、seed、optimizer、scheduler、warmup、precision、loss scope、
packing 和 truncation 合同。若使用 DeepSpeed，其 JSON 可配置并行和内存，
但 optimizer、scheduler、固定 batch/gradient accumulation、梯度裁剪和精度
不得覆盖本协议；记录配置 SHA-256。
参考代码在 Trainer 建成后读取实际 `accelerator.num_processes`，并与声明的
DP replica 数核对。若采用 TP/PP 混合并行，不能把总进程数当成 DP 数；服务器
应把 audit 改为读取真实 DP group 后再启用该并行方式。

### 9.1 配方选择

从 train 按固定 hash 取 1024 个完整 group 作为嵌套 tuning subset。四个配方是：

```text
rank ∈ {16, 32}
learning_rate ∈ {5e-5, 1e-4}
alpha = 2 × rank
dropout = 0.05
```

每个配方用同一 tuning seed 训练到 3 epoch，并在 epoch 1/2/3 生成 snapshot。
四个配方的 cosine scheduler 都以完整 3 epoch 为 horizon；epoch 1/2/3 是同一
训练轨迹上的 checkpoint，不是分别以 1/2/3 epoch 为 horizon 重跑。
仅用 dev 按配置中的固定排序选出唯一的 `(rank, learning_rate, epoch)`。不得用
任何 final 分数参与选择。选择记录必须绑定完整 1024 条 dev label 的 SHA-256
和 12 个 snapshot 的 adapter SHA-256，最终训练只能使用这份冻结记录。
每个训练目录同时保存 `training_setup.json`；推理与评分必须核对其中的
protocol、冻结的 experiment config、base revision、训练模式、seed、rank、学习率和
epoch。这样不能把同一 checkpoint 换个文件名后冒充另一组候选或另一训练 seed。
训练结束还要生成 `epoch_checkpoints.json`；final run 另生成
`selected_checkpoint.json`。正式推理重新哈希当前 adapter，并要求路径、epoch、
training identity、selection record 和权重 hash 同时匹配这些记录，防止把
另一份权重复制到同名 checkpoint 后冒充正式产物。
训练 seed 必须在 PEFT 创建 LoRA 参数之前显式作用于 Python、NumPy（若存在）、
Torch CPU/CUDA 和 Transformers RNG；不能只依赖 Trainer 构造后的 seed。

### 9.2 最终训练

使用选中的 rank 和 learning rate，从同一个 base checkpoint 分别以三个预注册
seed 在全部 4096 train groups 上重新训练。每个最终 run 仍按相同 cosine
schedule 训练满 3 epoch，并保存 1/2/3 checkpoint；正式评估只加载 dev 选中的
checkpoint epoch。记录 `schedule_horizon_epochs=3` 和
`selected_checkpoint_epoch=e`，不能把训练到 e epoch 的新调度冒充所选
checkpoint。三个 seed 都在全部 final 上评估并全部报告，不能只保留最好 seed。

正式协议为未量化 BF16 LoRA。若服务器只能运行 QLoRA，必须登记为另一个实验，
不能静默替换。单卡、多卡、并行和 micro-batch 由服务器决定，但有效 batch、
数据、epoch、seed 和优化器合同保持不变。

### 9.3 冻结工作量

- tuning：4 条训练轨迹 × 4096 episode × 3 epoch = 49152 次 episode exposure，
  产生 12 个 snapshot；
- final：3 个 seed × 16384 episode × 3 epoch = 147456 次 episode exposure；
- dev snapshot 推理：12 × 1024 = 12288 次；
- 四个 final split 的 matched bare + 三个 LoRA：20480 次；
- 同四个 final split 的 thinking-on 三 seed：15360 次；
- controls、rule-use、retention 合计 8336 次。

这些数值是科学工作量，不规定 GPU 数或并行方式。实际 wall time 应由服务器先
用 calibration 和一小段真实训练测吞吐后估算；不能因为预估慢或分数低而自动
删减已注册条件。

## 10. 推理侧对照

在 `final_combined_ood` 中按固定 hash 选择 64 个完整 group。对 matched bare
和三个最终 LoRA adapter 运行：

| 条件 | 改变什么 | 回答的问题 |
|---|---|---|
| normal_rgb | 不改变 | 正式任务 |
| oracle_symbolic | 只把 RGB 换成无损文字状态；规则语义和输出说明完全相同，答案不出现 | 若仍失败，问题不只在视觉 |
| blank_image | 保持帧数/尺寸/动作，图片变空白 | 是否只靠动作长度或模板猜 |
| final_frame_only | 删除历史和动作，只留相同末帧 | 末帧是否泄漏 |
| action_shuffle | 图像顺序不变，动作做非恒等置换 | 模型是否使用动作对齐 |
| cross_episode | 换成同组另一规则的完整 history | 预测是否跟随真正呈现的动态 |

`action_shuffle` 不是最强负对照，因为连续帧本身仍显示变化；它只诊断动作文字
的使用。`cross_episode` 是一一错排，donor 与 recipient 规则不同，必须同时
报告：

- 对 recipient 原标签的准确率；
- 对 donor 实际 history 标签的一致率。

只看到 recipient 准确率降低，不能判断模型是读懂了 donor 还是随机崩溃。

## 11. 可执行规则与 rule-use 诊断

严格两字段 DSL 只有四个合法程序，因此预测字段 exact 和固定 executor 的
functional exact 理论上应一致。二者不一致说明实现有 bug，不能把 executor
分数包装成独立能力证据。

为了进一步区分“会报标签”和“会用规则”，在固定小子集上给模型符号状态、动作
以及以下四种上下文：

- 正确规则；
- 它自己从 RGB history 预测的规则；
- 两字段都翻转的错误规则；
- 不提供规则。

每条 episode 使用两个能联合区分四种规则的 counterfactual probe，评分下一
状态。这个诊断不进入训练，也不改变 rule-only LoRA 的主问题。
它来自 16 个独立 scenario root；同一 root 下的规则、probe 和四种上下文都是
配对诊断，不能把每个请求当成独立样本，也不做请求级显著性推断。
probe 生成前必须把完整 `final_combined_ood` normal-RGB source run 作为正式
预测重新校验，包括 raw-to-answer、图片/Token/seed 记录和（LoRA 时）selection
identity；派生 receipt 保存 source rows SHA-256，评分诊断时再次提供并复核
同一 source artifact。

如果 rule exact 上升而 predicted-rule 的 next-state 使用能力不升，只能说
规则读出/输出对齐改善，不能说模型形成了可用世界模型。下一轮才应考虑加入
next-state 辅助损失。

## 12. 指标与统计

所有已执行请求中的空白或不合法语义输出都保留在固定分母中并记为错误。报告：

这里“空白或不合法输出”仍必须有一条带请求身份的 prediction row；它表示模型
确实被调用但没有给出合法答案。由于任务未执行、进程中断或文件丢失而完全没有
row，属于基础设施不完整，必须补跑后才能选配方或形成主结论，不能伪装成模型
的零分答案。
正式评分器还必须核对传入 label 本身是注册的完整 split/control、512 条
rule-use 请求或 36 条 retention 场景；不能把同步截短的 label 和 prediction
子集伪装成完整正式结果。除了数量、平衡和合法 SHA 格式，label rows 必须与
已审计 dataset directory 中对应的 canonical scorer manifest 逐行哈希完全
一致；prediction 也必须带同一 dataset audit identity。仅显式的 model-free
mock 模式可跳过此检查。

- parse rate；
- 两字段各自准确率；
- 严格 rule exact；
- C0–C3 加 INVALID 的混淆矩阵；
- 预测类别分布；
- 每个 final split；
- 每个 LoRA seed；
- private executor functional exact；
- controls、cross-episode donor agreement；
- rule-use next-state；
- LoRA 前后的静态状态读取保留情况。

主比较先在每个最大共享生成祖先 `root_family_id` 内对四条规则取平均，再对三个
LoRA seed 取平均（当前生成器中一个 root 对应一个 scenario group）：

```text
B_f = mean_r(bare_correct[f,r])
L_f = mean_s(mean_r(lora_correct[s,f,r]))
D_f = L_f - B_f
```

只对 root family `f` 有放回重采样 10000 次，计算配对 95% bootstrap interval。
四条规则、三个 seed 和同源 controls 必须随 root 一起移动。不能把
`group × rule × seed` 当作独立样本，也不能分别 bootstrap 两个模型后再相减。

这个 interval 衡量的是冻结测试 panel 中不同 scenario root 的不确定性；三个
训练 seed 在每次重采样中作为整体取平均，因此它不等价于“所有可能训练 seed”
的总体置信区间。本实验是固定规模的工程基线，不据此宣称普适统计显著性；报告
效应量、区间和逐 seed 结果，不只报告一个 p 值。

## 13. 事前解释规则，不是运行门控

下列三个完全数值化的条件全部满足时，可以表述为“在这个冻结的合成 panel
上，language-side LoRA 给出清晰的配对 rule-exact 改善”：

- `final_combined_ood` 三 seed 平均提升至少 5 个百分点；
- root-family-paired 95% interval 下界大于 0；
- 至少两个 LoRA seed 的方向为正。

这不自动等价于“模型进行了因果规则推理”或“形成了可用世界模型”。controls、
rule-use 和 functional check 是描述性诊断，不设置一个可后验裁量的二元总门。
应逐项报告下面预列的方向模式；若诊断与 rule-exact 改善矛盾，就收窄结论，不
把主提升改写为因果规则使用。无论分数多低，所有预注册运行都应完成。

典型解释：

- exact 和 functional 都提高，normal 明显优于负对照：支持规则读出改善；
- exact 提高但 rule-use 不提高：输出对齐改善，未证明可执行使用；
- oracle 高、RGB 低：视觉读取仍是主要瓶颈；
- oracle 也低：任务说明、推理或 identifiability 实现需要检查；
- normal 与 action-shuffle 接近：模型可能未使用动作；
- cross-episode donor agreement 上升：模型会跟随所呈现 history；
- 三个 seed 方向不稳或 interval 跨 0：结果 unresolved；
- LoRA 后静态读取明显下降：存在适配遗忘或接口退化。

## 14. 结论边界

本实验最多支持：

> 在同一合成任务族上游结果预先选定并固定的
> `r896__salient__operational` 接口和四规则合成 Switch-Door 环境内，
> Qwen3.5-9B 的原生视觉 history 规则读出水平，以及 language-side
> rule-only LoRA 的配对提升。

它不能证明：

- ARC-AGI-3 已解决；
- JEPA 有效或无效；
- 开放代码生成、EM、视频生成或在线规划已经实现；
- 模型获得了可泛化的世界模型；
- 896、salient 或 operational 中哪一个因素单独带来了上游优势；
- 未经同任务族接口调优的独立视觉泛化能力；
- 对真实游戏或未知规则空间有效。
