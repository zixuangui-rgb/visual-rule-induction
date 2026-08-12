# SwitchDoor Action-JEPA v2 实验协议

## 唯一研究问题

在相同动作融合位置、近似相同可训练容量、相同数据，以及相同
transition-pass/optimizer-step 预算下，
“先预测动作后果，再评价状态”是否优于直接评价动作；去掉 oracle 距离、
只从完整离线转移图和最终 `WIN` 传播价值后，这个差异是否仍存在？
这里不声称两条 recipe 的 FLOPs 或每参数更新量严格相同。

本轮不加入历史、搜索、LLM、隐藏规则或在线探索。

## 数据和实验单位

任务沿用固定的一按钮/一门/绿色终点环境。当前 RGB 完整显示控制状态；模型
只接收冻结 V-JEPA latent 和五个动作编号。每个布局枚举所有可达非终止状态的
五个动作。布局 root 是独立实验单位；D4 等价棋盘不能跨 split。

机器配置中的划分为 256 train、64 selection、256 fresh confirmation。v2
confirmation 生成时还会重建并排除 v1 全部 train/selection/confirmation
布局的 D4 orbit，避免 fresh confirmation 与既有实验布局重合。五个训练 seed
在同一布局上完成全部四臂，形成严格配对。为避免不同 arm/seed 的
early stopping 污染 2×2 interaction，全部四臂和五 seed 固定使用同一个
`t=20` 候选（Value/Predictor 第 20 epoch，Q 第 40 epoch）；selection 闭环结果
只作诊断。Confirmation 数据文件随数据集预先生成，但训练代码不读取；全部
checkpoint 冻结并绑定哈希后才编码 confirmation latent 并评分。看分后不得改变
科学配置或 checkpoint grid；只有同一绑定的确定性基础设施故障恢复可记录后重跑。
这是代码级隔离，不是密码学盲测。

## 2×2 正式条件

两种结构：

- `Action-JEPA + Value`：共享 predictor 每 seed 只训练一次；枚举动作预测五个
  下一 latent，再由对应 Value 评分。
- `Matched Direct-Q`：动作在空间 Transformer 前注入，与 predictor 同为 early
  fusion；参数量与 `Predictor + Value` 相差不超过 5%。

两种监督使用统一 return 尺度，`gamma=0.95`：

- oracle：真实 successor 距离为 `d` 时，target 为 `gamma**d`。
- terminal-only：训练视图不含 `distance / next_distance / oracle_actions`。
  done 直接来自环境 `State.terminated/WIN`，不由 distance 推断。
  Value 使用 `U(goal)=1`、`U(s)=gamma*max_a U_target(s')`；Q 使用
  `Q(s,a)=1`（到达终点）否则 `gamma*max_a' Q_target(s',a')`。target 每个
  Bellman round 同步冻结；完整五动作必须一起计算 max。

两个 Value 都只用真实 observed successor latent 训练；Predictor 生成的 successor
latent 只在 Action-JEPA 闭环控制和预测误差诊断中使用，不能进入 Bellman target。

预算为 Predictor 20 epoch、每个 Value 20 epoch、每个 Q 40 epoch；terminal
Value 与 Q 都按原始 transition row 训练，因此 P20+V20 与 Q40 在相同
batch size 下 optimizer steps 严格相同。为匹配 exposure，Predictor 用20次 balanced
pass，Value 用20次 natural pass；terminal Q 在同一个冻结 target 下依次用一次
balanced 和一次 natural pass，共20轮。五个 successor 动作只用于 Value 的
Bellman max。
Value 为 20 round×1 epoch，terminal Q 为 20 round×2 epoch。Q 每两个 epoch、
Value 每个 epoch/round 在 selection 做一次闭环诊断。训练分低不是停止理由。

## 指标和诊断

主指标是 confirmation 固定动作上限内的 layout-root macro 通关率；主比较为
`jepa_terminal - direct_q_terminal`，次比较为 oracle 下相同差。先在每个布局
内跨五 seed 平均配对差，再以布局 root 做 paired bootstrap；同时报告每 seed
差异，并报告两种监督间的 difference-in-differences。所有
`root × seed × arm` 均保留在分母。

同一 root-paired bootstrap 也描述性报告两条训练制度 simple effect（`JT-JO`、
`QT-QO`）、predictive-control recipe main effect、training-regime main effect 和
interaction；只有事前注册的主比较应用路线决策规则，其余区间不作多重确证声明。
所有区间均按固定五 seed 先在 root 内求均值，再重采样 root。

同一次运行自动输出 predictor 正确/打乱动作误差、真实/预测 successor 的 Value
误差与动作排名一致率、Q 五动作方差/tie/最优动作召回，以及开门率、无效动作和
失败阶段。Oracle-next 仅是诊断，不是第五个正式条件。

## 结论边界

terminal-only 表示“完整离线转移覆盖下的终局价值传播”，不表示模型解决了在线
探索或目标发现。结构比较同时改变预测式分解、辅助动力学监督和推理路径；
oracle/terminal 比较也同时改变标签、Fitted Bellman 训练和采样制度，因此都只能
解释为完整 recipe/training-regime 的差异，不能归因为单一 JEPA loss 或纯架构。
本实验也不能外推到历史推断、陌生机制、ARC-AGI-3 或通用智能。
