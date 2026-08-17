# SwitchDoor Action-JEPA V3.2.2：Cycle-Aware Controller 资格实验

固定数字、枚举、模型身份、数据预算和阈值只以 `config/experiment.json` 为准。

## 唯一研究问题

在 V-JEPA、T7 reader、Action Predictor、DualTargetValue 和 residual scale 全部冻结时，
一个不含可训练参数的 cycle-aware 动作选择器，能否在 fresh 布局上：

1. 提高 `learned + predicted` 的闭环效率；
2. 让原 V3.2.1 因无记忆 greedy 死循环而未通过的下游机制门获得资格？

旧 confirmation 上的巨大 cycle-breaker 收益只是开发证据。本轮用预先固定的规则和
全新 confirmation 重新检验，不能把旧结果当作正式证据。

本轮不训练模型，不设置 train/selection split，不重选 reader，不修改动作分数，也不
研究历史证据选择、长期记忆或 test-time weight learning。

## 唯一处理与严格对照

每一步先由相同的冻结链路产生五个动作分数。唯一自变量是动作选择器：

- `greedy`：直接选择最高分动作，完全平分时按注册动作顺序；
- `cycle_aware`：用当前**真实 RGB 的精确 frame ID** 查询五个动作的实际执行次数，
  只在次数最少的动作中选择分数最高者，完全平分仍按注册动作顺序。

cycle memory 只在一个动作真正交给环境执行后增加该动作计数。预测后继、候选动作和
未执行动作均不得写入 memory。每个 episode、belief condition、successor mode 和
controller 开始前必须清空 memory；不同运行之间不得共享状态。

该规则没有阈值、搜索深度、可训练参数或看图坐标接口。模型看不到计数；计数只用于
打破确定性重访。除动作选择器外，两臂的输入、模型、belief、动作预算和评分完全相同。

## 冻结来源与证据边界

reader 必须由 V3.2.1 的 selection receipt 锁定为 `t7_repaired`，并加载它的五个
seed-matched checkpoint；本轮禁止查看 fresh 结果后改用 L7/L24。对应 V3.2 的
Predictor、DualTargetValue、residual scale 和 encoder identity 按相同 seed 绑定。
旧 BeliefHead 不得进入链路。

运行前必须验证源协议、科学配置、selection receipt、旧 confirmation reader 门和全部
checkpoint 身份。旧 V3.2.1 的 `qualified=false` 不阻止本轮，因为其 reader 已通过而
下游 oracle flip 未通过；但旧报告只能确认来源，不能替代本轮 fresh 控制证据。

所有参数在正式运行前后都必须保持一致；不得创建 optimizer、更新 belief、用 query
事件补充 evidence，或把任何测试轨迹写回模型。

## Fresh confirmation 与配对设计

本包只有一个 fresh confirmation split。每个 base root 仍包含 L1 support、L2 query
以及绿色/蓝色正确的孪生 game。孪生共享布局、物理动力学和事实反馈前画面。

所有 root 及其 D4 等价布局必须与 V3、V3.1、V3.2、现有 V3.3 和 V3.2.1 的全部 split
隔离。生成器须可确定性重放；具体 seed、数量和 D4 commitments 只读配置。

完整网格是：

```text
root × model seed × target twin × belief condition × successor mode × controller
```

同一个 cell 在两个 controller 下严格配对。六个 belief condition 沿用 V3.2.1：
`learned`、`uniform`、`opposite`、`same_color_donor`、`oracle`、
`oracle_opposite`。`predicted` 是正式部署模式，`real` 只定位 Predictor 损失。

donor 仍由排序后的 root 组成不重叠 dyad，dyad 内双向提供同色 WIN evidence，不能按
结果挑 donor。

## 评分与统计单位

主指标仍为：

```text
efficiency = success × (oracle_steps / actual_steps)^2
```

主比较是在 `learned + predicted` 下，`cycle_aware - greedy` 的配对效率差。超时、
无效输出和失败都以零分留在固定分母，不能删除后重跑。

独立统计单位是 base root。先在 root 内平均两个 target twin 和五个 model seed，再做
root-paired bootstrap。seed、target、episode、step 和动作都不是独立样本。donor 效应
先在 dyad 内聚合，再以 dyad bootstrap。bootstrap 预算与 seed 只读配置。

方向翻转要求正向 belief 首先到达 query target，同时反向 belief 首先到达另一目标；
任一运行没有先到相应目标都记零。routing-goal reach 同样按“首先到达的可见目标是否
与 belief 指向一致”定义。这样 `oracle_opposite` 不会因为最终环境 WIN 仍绑定真实目标
而被错误评分。

## 资格规则

资格必须同时满足：

- V3.2.1 source receipt 的 reader 门仍有效；
- 冻结 T7 在本轮 fresh WIN frames 上的 twin-both-correct 门通过；
- 主比较的配对 bootstrap 区间下界大于零；
- 在 `cycle_aware + predicted` 上，oracle headroom、oracle flip、learned recovery、
  learned/opposite flip 和 same-color donor 门全部复现；
- `oracle` 与 `oracle_opposite` 在 `cycle_aware + predicted` 下分别以各自 belief 指向
  的颜色为 routing goal，二者合并后的 reach 区间下界通过注册阈值；
- 依次删除每个 model seed 后，所有注册点估计仍位于阈值正确一侧。

recovery ratio 在每次 bootstrap 内计算；oracle headroom 分母非正的重采样按失败处理，
不能丢弃。fresh twin 分类只用于检查 reader 是否发生分布漂移，不能重新选择或补训。
评分前须从注册 WIN-frame logits 重建每个条件的 belief/evidence 来源，并在对应 L2
layout 与真实 target dynamics 中逐动作重放全部 episode；仅让汇总数字彼此自洽不构成
有效运行。

状态按配置中的事前顺序判定：reader 来源或 fresh 读取失败是
`reader_distribution_shift_no_go`；reader 有效但主增益失败是 `controller_no_gain`；
主增益通过但其余下游门失败是 `downstream_no_go`；全部通过才是
`cycle_aware_controller_qualified_for_v3_3`。

## 诊断与结论边界

fresh 分类须汇总 CE、balanced accuracy、正确类概率、confusion matrix、twin-both-correct
和 paired twin logit gap。精确状态图上限、重复真实 frame、短循环和
“按钮—开门—过门—目标”的失败阶段也必须报告，但只解释结果，不能替代正式门。
RealNext 只能帮助区分 Predictor 与其余链路。

阳性结果最多证明：在受控 SwitchDoor 中，注册的非参数动作记忆能改善并资格认证这条
冻结的单次 WIN-frame 控制链。只有此时 V3.3 才能接入“冻结 T7 两 logits + 同一
cycle-aware selector”。

它不证明噪声历史中的证据选择与保持、自主发现未知成功条件、在线权重学习、
ARC-AGI-3 能力或通用智能。
