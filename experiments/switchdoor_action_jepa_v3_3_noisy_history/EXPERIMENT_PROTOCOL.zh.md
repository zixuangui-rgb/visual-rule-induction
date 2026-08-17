# SwitchDoor Action-JEPA v3.3：跨关噪声历史资格实验

这是协议 revision 2。固定数字、枚举、身份摘要、预算和阈值只以
`config/experiment.json` 为准。

## 唯一研究问题

冻结的 T7 reader 已能从一张真实 `WIN` 后继画面读出目标颜色，冻结的
cycle-aware 控制链也已能让这个 belief 改变路线。本实验只问：

> 一个离线训练、测试时冻结的历史 GRU，能否从包含真实非 `WIN` 干扰和跨关延迟的
> 事件序列中找出、保留并跨布局使用目标证据？

本轮不加入自主探索、未知规则发现、query 内记忆更新、LLM、搜索或测试时权重学习。

```text
每个真实事件的后继 RGB
        ↓ 冻结 V-JEPA + 冻结 seed-matched t7_repaired
   两个 logits（green, blue）+ action + factual status
        ↓ 唯一可训练的事件投影 + 单层 GRU
                   belief
        ↓ 冻结 Predictor + DualTargetValue
        ↓ 固定 cycle_aware selector
                一个真实动作
```

## revision 2 的修订边界

旧实现把失败的 V3.2 BeliefHead hidden feature 交给 GRU，并用无记忆 greedy 选择
动作。二者都已被后续实验否定。revision 2 只修订接口：

- 历史视觉输入改成 V3.2.1 合格 `t7_repaired` 的两个 logits；
- Predictor、DualTargetValue 与 residual scale 仍来自 V3.2，并保持冻结；
- 所有闭环只使用 V3.2.2 注册并合格的 exact `cycle_aware` selector；
- 新增 `win_gated` 非 WIN 输入依赖诊断、fresh T7 正控和 oracle 下游正控。

原 V3.3 roots、target-blind L1、噪声与 delay 网格、GRU 容量和训练预算不变。旧
revision 1 checkpoint 与新接口不兼容；本轮 checkpoint schema 为配置注册的 v2。

## 任务和信息边界

环境仍是一组按钮、门和两个可见目标。隐藏目标颜色在 L1 与 L2 之间保持不变。
L1 先开门，再按预先注册且不读取 target bit 的顺序探测目标，直到环境事实返回
`WIN`。L2 使用新布局。

冻结 T7 对历史中的每个真实 successor RGB 独立产生两个 logits。历史 GRU 只接收：

- 两个 logits，顺序固定为 green、blue；
- 该事件真实执行的动作；
- 环境事实返回的 `CONTINUE/WIN`；
- 时间顺序和有效序列长度。

它不接收 target label、规则文字、坐标、door bit、root/split/condition、probe order、
delay、donor、oracle 距离或未来计划。query 中的真实事件和 Predictor 产生的候选
后继都不写回历史。

V3.2.1 只认证了事实 `WIN` 后继上的 T7 输出。非 `WIN` 真实帧的 logits 在本实验
中是有意加入但未获资格的干扰输入，不能被描述成已经合格的单帧目标证据。

## 数据合同

### Target-blind L1

每个 root 同时生成绿色/蓝色目标孪生和两种目标访问顺序。L1 物理 planner 不接受
隐藏 target 参数：先完成注册的真实中性循环，再到按钮、`INTERACT`、按注册顺序
访问目标。两个孪生在第一次事实目标反馈前动作与 RGB 相同；之后的差异只能来自
环境的真实 `CONTINUE/WIN`。

### L2 跨关延迟

注册 L2 prefix 只包含真实、目标无关的中性事件。每个完整循环回到完全相同的 L2
初始物理状态，门仍关闭，不进入目标。因此 delay 只改变历史长度，不改变正式
query RGB、物理状态、oracle 距离或合法动作。正式效率从共同 query 开始计步，
prefix 不计入 `actual_steps`。

训练与 selection 使用已注册的较短 delay；confirmation 含训练未见的最长 delay。
train 和 selection 的所有指标只作描述，不能满足或替代任何资格门。fresh T7 正控、
oracle 下游正控、四个历史门和五次 LOSO 都只在 confirmation 上计算；其中正式历史
结论位于配置注册的最长 confirmation delay，其他 delay 只用于保持能力诊断。

### 划分、独立单位和后注册不重叠

train、selection、confirmation 以完整 base-game root 隔离。一个 root 的两关、
孪生、probe-order、delay 和 D4 等价布局必须处于同一 split。独立统计单位是 root；
seed、twin、probe order、episode 和 transition 都是 root 内重复。

V3.3 bank 在 V3.2.1/V3.2.2 之前注册，不能把后来实验机械追加到
`predecessor_exclusions`，否则会生成另一套 V3.3 roots。验证必须按配置顺序重放：

1. 先用原三项 predecessor 重放 V3.3 current bank 并核对 current digest；
2. 再按 V3.2.1 自己的排除链和 recipe 重放其 bank；
3. 最后按 V3.2.2 自己的排除链和 recipe 重放其 bank；
4. 核对三个 current bank 的 digest、later/all-union digest 及 pairwise overlap 为零。

本轮不重新生成或替换已经注册的 V3.3 bank。

## 上游资格和身份绑定

服务器只需提供三类上游材料：V3.2.1 T7 checkpoint 目录、V3.2 controller checkpoint
目录和 V3.2.2 final confirmation report。

V3.2.2 report 是唯一上游资格事实源。运行前必须从报告中的完整 metric、CI 和五次
LOSO 数值重新推导每项 pass、`qualified` 与最终 status，并核对 protocol/config、
winner、controller 和上游 T7 读出门；随后对五个 seed，把
report 中 `model_receipts[seed].reader` 与实际 T7 文件、
`model_receipts[seed].controller_v3_2` 与实际 V3.2 文件逐一重绑定。缺文件、hash/状态
摘要不同、seed 错配或报告不合格均停止，不得在 V3.3 数据上重训上游组件。

冻结组件包括 V-JEPA、T7 reader、Predictor、DualTargetValue 和 residual scale。
legacy V3.2 BeliefHead 不实例化、不推理，checkpoint 中对应 state 只为重绑定 V3.2.2
receipt 而计算 provenance hash。唯一可训练参数是 HistoryBeliefHead 的 action/status
embedding、事件投影、单层 GRU 和二分类 readout。

每个训练 seed 固定使用注册末 epoch checkpoint；selection 只能报告训练健康度和
delay 曲线，不能选择最好 seed、epoch 或 checkpoint。

## 历史条件

所有条件共享同一 query、同一冻结模型、同一动作预算和 exact cycle-aware selector：

- `correct`：当前 target 的完整真实 L1 加相同 L2 prefix；每个事件都使用冻结 T7
  logits、action 和 factual status；
- `uniform`：固定 `[0.5, 0.5]`，不调用历史模型；
- `opposite`：只把 L1 换成同 root、同 probe order 的相反 target 孪生；
- `same_color_donor`：只把 L1 换成固定 donor dyad 中同 target、同 probe order 历史；
- `reset`：删除 L1，只读同一 L2 prefix；零 delay 时按注册规则使用 uniform；
- `evidence_masked`：从第一次进入可见目标到 L1 结束，对每个事件的 `[g,b]` 单独令
  `m=(g+b)/2`，再替换为 `[m,m]`；只删除 green-minus-blue 方向信息，保留该事件的
  common-mode 均值/偏置以及 action、factual status、事件顺序和有效长度；
- `win_gated`：对所有非 `WIN` 事件使用同一逐事件 common-mode 变换，保留真实
  `WIN` logits 与全部 action/status/order/length；这是诊断，不是第五项资格门；
- `win_only`：绕过 GRU，先对正确 L1 事实 `WIN` 的 T7 两 logits 做 softmax，得到
  `[p_green,p_blue]` 后再交给控制器；
- `oracle` / `oracle_opposite`：评估器私有 one-hot belief，只作下游正控。

donor 按 split 内 root 字典序组成互不重叠的相邻 dyad，不能按结果挑选。donor 效应
以 dyad 为 bootstrap 单位，避免把共享 donor 的两个 query 当成独立样本。

`evidence_masked` 精确回答“目标后缀的 T7 方向性 logits 是否带来额外行为收益”。
common-mode 变换避免用固定零向量制造新的分布外标记，并保留动作和
`WIN/CONTINUE`，因此模型不能仅靠轨迹长度、停止位置、factual status 或 logits 的
共同偏置通过本门。它不证明所有视觉信息都被隔离，也不排除其他允许输入的作用。
`win_gated` 与 `correct` 的差异帮助判断模型是否依赖或受扰于非 WIN logits；它不是
过滤能力的资格门，也不能单独证明模型已经学会过滤。

## 冻结闭环

历史只在 L2 query 开始前读取一次，belief 随后固定。每一步由 Predictor 生成五个
候选后继，DualTargetValue 给出双目标分数，再按 belief 加权。

动作选择器严格等同 V3.2.2：以当前真实 frame ID 维护每个动作的真实执行次数，只
在最小次数动作中选最高分，分数平局按动作注册顺序；选中并真实执行后才递增计数。
预测候选不写计数。每个 episode、condition 和 successor mode 都清空记忆。本轮没有
greedy 对照，也不能调 cycle-aware 超参数。

`predicted` successor 是正式部署链路；`real` successor 仅作配置列出的定位诊断，
不能替代失败的 predicted 门。

## 正控、资格门和状态

所有注册 episode 都留在固定分母，失败或超时记零。先在 root 内平均 twin、probe
order 和五个 seed，再按配置做 paired root bootstrap；donor 使用 dyad bootstrap。
所有区间统一使用配置注册的 percentile bootstrap 及 `[0.025,0.975]` 分位数，不得
按结果改用其他区间算法。

在解释历史模块前，必须依次通过：

1. 上游 V3.2.2 report 与实际文件的资格和身份重绑定；
2. fresh V3.3 confirmation 事实 `WIN` 帧上的 T7 twin-both-correct 全量 roots
   区间门及五次 leave-one-seed-out 点门；train/selection 只作描述；
3. cycle-aware predicted 链路上的 oracle headroom 与 oracle/opposite 方向翻转正控。

fresh reader 失败时状态为 `fresh_reader_no_go`；oracle 下游正控失败时为
`downstream_positive_control_no_go`。这两种情况使历史闭环结果不可归因，不能写成
GRU 失败。

正控通过后，HistoryBeliefHead 必须同时满足四个原有门：

1. `correct - uniform` efficiency 的配对区间下界为正；
2. `correct/opposite` 的首次目标方向翻转区间下界超过随机水平；
3. `same_color_donor - uniform` 的 dyad-bootstrap 区间下界为正；
4. `correct - evidence_masked` efficiency 的配对区间下界为正。

还必须逐一去掉五个 seed，重算四项历史门的点估计；每次都要留在相应阈值的合格
一侧。LOSO 防止某一个 seed 独自贡献全部效果，但不把 seed 当作独立统计单位。

只有正控、四门和五次 LOSO 全部通过，status 才是
`history_qualified_for_v4`。任何历史门或 LOSO 失败均为
`history_not_qualified`，不能用分类准确率、单步分数或 `win_gated` 诊断替代。

## 结果解释

- `win_only`/`win_gated` 好而 `correct` 差：优先定位对非 WIN logits 的依赖或敏感性；
- 短 delay 好而最长 delay 差：保持或长度泛化不足；
- `correct + real` 好而 `correct + predicted` 差：Predictor 接口仍有限制；
- opposite 不翻转：历史内容没有在行为上被因果使用；
- donor 失败：可能依赖 L1 布局或轨迹捷径；
- evidence-masked 不降：T7 的 green-minus-blue 方向信息没有提供额外闭环收益；
- oracle 正控失败：先修下游，不解释历史模块。

这些都是有效结果。不得删 root、删 episode、补训、换 seed/checkpoint，或看过
confirmation 后改阈值和条件。

## 必须保存

- 每个 root/target/probe/seed/condition/mode 的 belief 与闭环原始行；
- fresh T7 分类行、各 delay 的 history 分类与概率；
- 三类上游材料的文件 hash、state identity 和逐 seed 重绑定 receipt；
- 每个 seed 的 in-process provenance receipt：fresh reader/history belief 来源核验、
  frozen-score cache entries+SHA256，以及 exact cycle-aware 逐动作重放通过标记；
- v2 checkpoint、训练曲线、分层抽样 receipt 与 selection 诊断；
- fixed-denominator 核验、逐 root/dyad 配对量、bootstrap、LOSO、status 和失败阶段；
- current/later bank replay digest、union digest 与 overlap 核验。

root/D4 泄漏、target-blind planner 读取答案、孪生 query 不一致、prefix 改变 query、
私有字段进入 forward、上游身份不符、冻结参数变化、预测事件写历史、cycle-aware
记忆未按 episode 重置、prefix 计入正式动作数、缺失行移出分母、confirmation 后补训
或 test-time 更新，均应 fail closed。

## 结论边界

阳性结果最多证明：在受控 SwitchDoor 中，一个监督训练、测试时冻结的 GRU 能通过
已注册的 T7 两-logit 事件接口，从 target-blind 真实历史中选择并保持一位目标信息，
在包含注册非 WIN 与跨关干扰的情况下完成 fresh L2 控制。`win_gated` 仅诊断其对
非 WIN logits 的依赖，阳性结果不单独证明“过滤”机制。

它不证明自主探索、未知成功条件发现、query 内在线记忆、隐藏机制归纳、
test-time learning、LLM 推理、ARC-AGI-3 能力或通用智能。
