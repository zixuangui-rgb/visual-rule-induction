# J2b 科学协议：同状态四个真实 MOVE 反事实

## 1. 唯一研究问题

J2a 的每个 current 只配过一个成功 MOVE。虽然四个方向在整个数据中平衡，
模型仍可能从布局或 current 推测“这里唯一会出现哪个 MOVE”，而没有真正学会
四个 action token 的方向语义。

J2b 不重新训练。它直接使用 J2a 已冻结的六个 checkpoint，在全新布局的同一个
support、同一个双门关闭 `q0` current 上，分别输入：

```text
MOVE_UP / MOVE_DOWN / MOVE_LEFT / MOVE_RIGHT
```

问题是：模型能否零样本预测四个不同的一步下一 latent？

## 2. 数据与独立单位

只生成一个冻结后的 confirmation split，共 128 roots。root 是唯一独立统计
单位；四个动作是同 root 内的重复反事实，不是四个独立样本。

在采样布局之前，按 accepted index 固定 `query direction × hidden rule`
的 2×4 full-factorial schedule，每格严格 16 roots。不能根据布局难度或模型
结果改变已指定的 cell。

每个 root 只有一个 support rule 和一个 query direction：

- support 位于相反颜色的 switch，真实执行两次 `INTERACT`，并且该两步历史
  只能兼容指定规则；
- current 是 query switch 上双门关闭的 `q0`；
- query switch 的四邻必须全是普通地板；
- 从同一个 `q0` 分别调用 oracle `step` 执行四个 MOVE；
- 四个 target 必须彼此不同、恰好移动一格、门状态不变且 episode 未终止。

所有分支共享完全相同的 support frame IDs 和 current frame ID。action target
按 action 名连接，分支 slot 或 JSON 存储顺序不能进入模型。

新 root 的 canonical visual orbit 必须排除 J0.5、J1、J1.5、balanced probe
和 J2a 的全部既有 split。

## 3. 模型条件

不进行 J2b 训练、微调、selection 或 seed 选择。原样评分 J2a 的：

- `query_only × 3 seeds`：唯一主条件，用于隔离四方向 action grounding；
- `history × 3 seeds`：次级迁移诊断，只说明平衡规则分布下保留情况。

每个 checkpoint 使用自身冻结的 residual scale。J2b confirmation 不能重新
估计任何训练归一化量。

因为每个 root 只有一个 support rule，本轮不能声称检验了“同一 current 下
替换不同 history 的鲁棒性”。

## 4. 主指标与控制

对每个 current，把四动作 prediction 和 target 分别减去各自的四动作均值：

```text
center(pred_a) = pred_a - mean_b(pred_b)
center(true_a) = true_a - mean_b(true_b)
```

然后在 root 内聚合：

```text
R²_4move(root) =
1 - Σ_a ||center(pred_a)-center(true_a)||²
      / Σ_a ||center(true_a)||²
```

最后对 128 roots 宏平均。完美为 1；四动作输出相同为 0；负值表示比忽略动作
更差。

必须同时报告：

- absolute copy-relative R²；
- 每动作 strict nearest-target accuracy 与 4×4 confusion；
- 四动作 identity assignment 是否为严格唯一最小代价；
- query direction、assigned rule 和 action 分层；
- collapsed-token control：四分支都输入同一个 MOVE token，主 R² 必须为 0；
- opposite-token permutation：交换上下、左右映射；
- 正序和逆序调用 action 后按 action 名还原，prediction 必须一致；
- 三 seed 全报及 root bootstrap 区间。

严格比较出现 tie 时记错，不能依赖 assignment 实现的任意 tie-breaking。
为避免不同数值后端的无意义末位误差，结构 sanity 事前冻结为：
action-order 最大绝对差不超过 `1e-6`，collapsed centered R² 绝对值不超过
`1e-8`。它们只判断实现是否保持同一计算，不是模型能力门控。

## 5. 冻结与无效条件

J2b 的配置、协议、生成器、scorer、依赖身份和六个 J2a checkpoint 哈希必须先
冻结，随后才能生成 confirmation。

只有以下情况使实验无效并需要修复：

- 四分支不是同 support/current；
- 某个 MOVE 未真实成功、target 重复或改变门状态；
- action 名与 target 错配；
- prior-orbit 或精确 PNG 泄漏；
- checkpoint、encoder 或冻结身份改变；
- 分母、模型集合或评分定义改变；
- 出现非有限计算或证据缺失。

分数低不是停止条件。本实验没有性能硬门。

## 6. 结论边界

正结果只支持：

> J2a 已冻结模型在全新 SwitchDoor 布局、双门关闭 q0、四个均可成功执行的
> 情况下，能从完全相同的 current 分辨四个 MOVE token 的方向后果。

它不证明 `INTERACT` 与四 MOVE 的完整五动作联合语义、open-door 状态、
blocked move、混合动作 rollout、导航、规划、代码生成或 ARC-AGI-3 迁移。
