# SwitchDoor Action-JEPA v3：跨关目标历史

固定数字与枚举值只以 `config/experiment.json` 为准。

## 唯一研究问题

模型从一条完整、真实且成功的 L1 轨迹编码出游戏记忆后，这份记忆能否在权重
完全冻结时，提高同一游戏 L2 新布局的闭环控制效率？

本轮只检验一个跨关共享 bit：两个可见目标中，哪个颜色在本局返回 `WIN`。
同一 game 的 L1/L2/L3 共享答案；不同 game 可有不同答案。完整 RGB 正常显示
按钮、门和两个目标。模型不额外接收目标答案、规则文字、坐标、距离或未来
oracle plan；L1 中已经真实执行的动作属于可见历史。

## 任务与可识别性

每个 base-game root 包含三个不同布局，并产生绿色正确、蓝色正确两个孪生
game。孪生 game 的物理布局和每个匹配状态的 RGB 必须完全相同，只有进入目标后
环境返回的 `WIN/CONTINUE` 不同。D4 等价布局不能跨 split。

L1 support 由 oracle 生成最短动作序列，再在环境中逐步真实执行并记录；模型只
看到所得 RGB latent、动作和 `CONTINUE/WIN`，不看到显式 plan、距离或目标标签。
L2、L3 从各自初始状态执行一次真实闭环；训练使用两关完整可达状态—动作图。

如果没有相反目标孪生、或者当前 RGB 能泄漏目标，Carry/Reset 差异就不能归因于
历史，数据验证必须停止。

## 模型与信息流

```text
真实 L1: (z_t, a_t, z_{t+1}, status)序列
                 -> EventEncoder -> 单层 GRU -> context h

L2/L3 当前 z + 候选动作 a -> 冻结 Action-JEPA -> 预测后继 z_hat
                                                   |
                                     Value(h, z_hat) -> 选一个真实动作
```

V-JEPA、Action-JEPA、EventEncoder、GRU 和 Value 在 confirmation 全部冻结。
Action-JEPA 不接收 history；它仍只负责共享视觉动力学。History 只进入 Value，
回答“在本局中哪个后果更值得追求”。

本轮故意采用固定 L1 context，而不是连续在线 GRU：

- `Carry`：编码完整真实 L1 成功轨迹一次，L2/L3 内保持不变；
- `Reset`：使用相同 checkpoint 和相同 query，但 context 为全零；
- query 中发生的真实事件和预测事件都不写入 context。

这先隔离“跨关成功历史是否有因果用途”。query 内持续更新记忆属于下一轮变量。

## Terminal-only 训练

Predictor 用真实一步转移学习归一化 latent residual，完成后冻结。它不接收目标、
距离、oracle 动作或历史。

EventEncoder、GRU 与 HistoryValue 使用完整 L2/L3 可达状态-动作图做同步 fitted
Bellman。对真实转移 `s --a--> s'`，先在一轮内冻结 target Value：

```text
y = 1                                      if s' returns WIN
y = gamma * max_b V_target(h, real(s' --b--> s'')) otherwise
```

`max` 必须覆盖 `s'` 的五个真实动作后继；预测 latent 不能生成 Bellman target。
对于同一个 `y`，student Value 同时拟合真实后继与冻结 Predictor 的预测后继：

```text
0.5 * (V(h, real_z_next) - y)^2
+ 0.5 * (V(h, stopgrad(pred_z_next)) - y)^2
```

Carry context 与零 context 等权训练。该双域损失直接处理 v2 已观察到的
Predictor→Value 部署偏移，但不让 Value 梯度改变 Predictor，也不把预测结果写入
memory。done 只能来自环境 `WIN`，不得从 oracle distance 生成。

## 正式比较与统计

同一个 checkpoint、同一个 L2 query 同时评估：

- `carry_history`：完整 L1 context；
- `reset_history`：全零 context。

唯一主指标为 L2 efficiency：

```text
success * (oracle_steps / actual_steps)^2
```

失败固定为 0；成功步数不可能小于精确 oracle。L2 首次到达的目标是否正确是关键
机制指标。L3 在同一 root 的另一布局重复该对照，只作诊断，不并入主证据。

先在每个 base-game root 内平均两个目标孪生和五个训练 seed 的
Carry−Reset 差异，再以 base-game root 做 paired bootstrap。所有注册 episode 均
保留在固定分母。该区间条件于五个注册训练 seed，只估计新同分布 base game 的
不确定性，不支持对所有训练随机性的总体结论。

`opposite-target swap` 将 query game 的 Carry context 替换为同 root、相反目标
孪生 game 的真实 L1 context。只有正常 Carry 首先到达正确目标、且交换后首先到达
相反目标时，方向性翻转才计 1；没有到达任何目标计 0。按 root bootstrap 后，
翻转率区间下界必须超过 0.5，才能通过机制资格检查。

同一次运行还报告 Predictor 正确/打乱动作误差、真实/预测后继 Value 与五动作
排序一致率、oracle-next 与 predicted-next 闭环、错误目标访问、无效动作和失败阶段。

## 事前解释

- L2 Carry−Reset 主区间下界大于零，且方向性翻转率区间下界超过 0.5：支持
  成功 L1 历史中的目标 bit 被功能性复用。
- Carry 有优势但 swap 无效：只能报告 history-recipe 差异，不能声称目标记忆。
- oracle-next 有优势而 predicted-next 没有：主要瓶颈仍在 Predictor→Value 接口。
- Reset 在两类孪生目标上稳定表现过高：优先判定目标泄漏或采样不平衡。
- 低分、tie 或某 seed 失败是实验结果，不得删 episode 或临时改 checkpoint。

本轮不能证明 query 内持续记忆、未知机制推断、无成功示范的目标发现、在线探索、
test-time weight learning、搜索、LLM 推理或 ARC-AGI-3 能力。
