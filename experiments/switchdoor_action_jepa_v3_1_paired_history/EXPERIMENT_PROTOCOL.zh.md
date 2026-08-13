# SwitchDoor Action-JEPA v3.1：配对历史资格实验

固定数字与枚举值只以 `config/experiment.json` 为准。

## 唯一研究问题

当绿色正确和蓝色正确的成功历史在完全相同的 query 状态上成对训练时，冻结权重
的控制器能否根据历史内容改变动作排序，并提高 L2 新布局的闭环效率？

v3 已观察到 Carry、Reset 和 opposite-history 的行为几乎完全相同。本轮不增加任务
难度、模型规模或在线探索，而是修复一个更基础的可识别性问题：原目标允许模型用
两种目标的平均策略取得较低损失，历史不是答对训练题的必要条件。

本轮要求同一张 query 画面分别与两条相反的真实成功历史配对。若模型忽略历史，
它就不能同时还原两种目标下的 Value 差异和关键状态动作排序。

## 任务与数据

环境、动作、L1/L2/L3 结构和 v3 相同：一个按钮、一扇门、两个可见目标。站在按钮
上执行一次 `INTERACT` 后门永久打开；同一 game 内只有一个目标返回 `WIN`，该目标
颜色在三关保持不变。

每个 base-game root 产生绿色正确和蓝色正确两个孪生 game。二者共享布局、物理
状态和 RGB，只在进入目标后的事实状态 `WIN/CONTINUE` 上不同。L1 support 是 oracle
路线在环境中逐步真实执行后留下的完整轨迹；模型只看到真实 RGB latent、动作和
事实状态，不看到 oracle 路线、距离或目标标签。

训练对 L2/L3 的完整可达状态—动作图计算 terminal-only 精确回报。唯一即时奖励是
环境返回的 `WIN=1`；其余转移奖励为零。精确图回报只是把这个终局事实按注册折扣
传播到训练 target，不是模型输入，也不加入人工中间奖励。

这仍然是有意采用的强训练监督：trainer 知道孪生目标身份，并用完整 transition
graph 分别构造两组回报和最优动作集合。正式模型 forward 不接收这些私有字段，
但本轮也不检验仅凭稀疏在线奖励自行发现目标。阳性结果只用于确认历史表示—Value
接口具备读取成功证据的能力，为下一轮撤掉 oracle support 做资格检查。

设相同物理状态为 `s`，目标孪生为 `t∈{green,blue}`，五动作图回报为
`Q_t(s,a)`，精确最优动作集合为 `O_t(s)`。关键状态定义为：

```text
O_green(s) != O_blue(s)
```

浮点并列按配置中的固定容差保留为集合，不把并列任意改成单一标签。训练、
selection、confirmation 以 base-game root 隔离；同一 root 的三关、目标孪生和
D4 等价布局不得跨 split。这里的 D4 保留绿/蓝可见角色；颜色交换会改变本实验的
可见目标语义，不当作同一几何变换。独立统计单位始终是 base-game root，不是 transition、
关卡、seed 或 episode。

为使 confirmation 真正新鲜，生成器还必须用注册的 v3 生成合同重放其全部 train、
selection 和 confirmation 布局，并把每个布局的完整 D4 orbit 作为 reserved set；
v3.1 的任何 split 都不得接受这些布局。该检查不依赖服务器保留旧数据文件。

## 固定 Predictor

每个训练 seed 只训练一个 Action-JEPA Predictor，四个 arm 共享它。Predictor 使用
训练 split 的真实一步转移，完成后冻结；不接收 history 或目标信息。

对每个候选动作，Value 同时在真实后继与冻结 Predictor 的预测后继上训练，权重
按配置固定。预测后继只作为 student 输入，不能生成回报 target、写入历史或接受
Value 梯度。这样既保留正式部署接口，也能用 `RealNext` 诊断 Predictor→Value
接口是否破坏了历史条件下的排序。

## 四个训练 arm

### A0：Legacy v3

原 v3 的单层 GRU、HistoryValue、joint Carry/Reset loss、同步 fitted Bellman 与
超参数保持不变，但在 v3.1 的 fresh data 和注册 seeds 上重新训练。A0 是协议层的
忠实 legacy control，不是旧 checkpoint 或旧结果的逐 bit 数值复跑。它只检查 v3
式训练是否再次产生相同性质的零效应，不参与选择 A1 或 A2。

### A1：Paired-GRU（预注册主模型）

历史仍由原单层 GRU 编码完整、有序、真实的 L1 support。训练 batch 以匹配的
`(root, level, physical_state, green-history, blue-history)` 为基本单位，两个目标共享
同一个 query 状态和五个候选动作。

令 `S_t(s,a)` 为在历史 `h_t` 下对候选后继的 Value score。总目标包含：

1. **图回报回归**：分别拟合 `S_t(s,a)` 与 `Q_t(s,a)`；
2. **孪生差分**：逐动作拟合
   `(S_green-S_blue)` 与 `(Q_green-Q_blue)` 的差；
3. **集合动作排序**：只在关键状态上，要求最优集合中得分最高的动作至少比
   非最优集合中得分最高的动作高出固定 margin。

配置中的 `critical_weight` 使回报回归和孪生差分在关键状态获得额外权重。训练每个
batch 固定一半关键状态、一半非关键状态；两个池在单个 batch 内无放回、跨 batch
重新抽取，因此这是明确的分层有放回优化分布，而不是“每 epoch 遍历全图”。每个
epoch 固定 `ceil(N / batch_size)` 步，并记录两类样本的 draw、unique coverage 和重复数。每个
batch 的关键状态比例也固定。集合排序在最优集合包含全部动作时记为零。

### A2：Paired Evidence Memory（预注册后备诊断）

A2 使用与 A1 完全相同的数据、Predictor、优化预算和三项配对目标。唯一变化是
历史表示：不再把整条 L1 压成一个 GRU 向量，而是保留 L1 最后一个真实 `WIN` 事件
的后继观察所对应的 49 个视觉 token。每个候选后继的 token 通过 cross-attention
读取这些 evidence tokens 后评分。

这不是私有目标或 oracle 标签；它是模型在 L1 中真实观察到的成功画面。A2 用于
区分“训练目标仍不足”和“GRU 压缩/融合路径丢失成功证据”。它不是看过
confirmation 后自由更换的模型。

### B：No-History

B 是独立训练、预算匹配的六层 state-only Value。它接收相同 query 状态、真实/预测
后继和两个目标孪生的训练行，但不接收任何历史。两个孪生的矛盾 target 均保留，
让优化自然得到无历史条件下可达到的平均解；不得预先删行、改标签或故意把 target
设为零。其可训练参数量必须落在配置规定的 A1 参数量比例区间内；训练报告保存实际
参数量和比例。

## 训练与选择

四个 arm 使用相同训练 roots、五个注册训练 seeds、视觉 latent 和每 seed 的同一
冻结 Predictor。A1/A2/B 使用相同优化器、epoch 数和 batch 预算；A0 使用其注册的
同步 fitted Bellman 轮数，以忠实复现 v3。

selection split 只用于检查训练稳定性、数据合同和已注册诊断，不按 arm、seed、
epoch 或 Bellman round 选择 checkpoint。每个 arm/seed 固定使用最后一个注册训练
状态。不得根据 selection 或 confirmation 临时改变 loss 权重、margin、采样比例、
模型结构或训练时长。

## Confirmation 与主判断

confirmation 使用从未参与开发的新 roots；看分后不得改变科学配置、模型或 checkpoint
再评分。同一已绑定 grid/config 的确定性故障恢复可以重跑，但必须记录。全部模型参数、视觉编码器、
Predictor 和归一化统计冻结，不创建 optimizer，也不做 test-time learning。

正式闭环使用 `PredNext`。唯一主比较为：

```text
同一 A1 checkpoint、同一 query 的：
A1 correct-history L2 efficiency - A1 reset-history L2 efficiency

efficiency = success * (oracle_steps / actual_steps)^2
```

失败与超时均为零并保留在固定分母。先在每个 root 内平均两个目标孪生和五个注册
训练 seed，再以 root 做 paired bootstrap。

A1 只有同时满足以下两项才通过：

1. 上述同 checkpoint 历史干预效率差的配对 CI95 下界大于零；
2. opposite-history 方向性翻转率的 root-bootstrap CI95 下界超过 0.5。

方向性翻转要求：query 不变时，正确历史首先到达正确目标，而换入同 root 相反
孪生的真实 L1 历史后首先到达相反目标；没有到达目标计零。

## 预注册层级

先且只先判断 A1：

- A1 通过：支持 GRU 历史被功能性使用；A2 仅作描述性诊断。
- A1 未通过：再以同一 A2 checkpoint 的 correct−reset 效率差和相同 flip 门判断 A2。
- A1 失败而 A2 通过：支持瓶颈主要位于 GRU 压缩或历史—候选后果融合路径；不能
  把 A2 写成 A1 成功。
- A1、A2 均失败：当前配对训练仍未建立可靠历史控制，不扩大模型、不进入自主探索。

不得比较 A1/A2 的 confirmation 分数后选择较高者，也不得把 A0、A2 或某个 seed
改称新的主模型。

A1 correct-history 与 B no-history 的差异仍完整报告，但它同时改变模型结构和训练
目标，只是 secondary recipe baseline，不能作为历史的因果主指标。

## 同一次运行必须报告的诊断

- A0、A1、A2、B 的 `PredNext` 闭环结果；
- A0/A1/A2 的 correct、opposite、reset 三种 history intervention；B 只运行唯一的
  `none` 条件，不能复制成三份伪重复；
- `RealNext` 与 `PredNext` 的闭环和关键状态五动作 top-1 一致率；
- 关键状态占比、每 batch 实际占比、真实/预测最优动作集合召回和 history-swap score 变化；
- Predictor 正确动作/固定错位动作误差及真实/预测后继 Value top-1 一致率；
- 每个 root、target、seed、level、arm、history condition、successor mode 的原始行，
  以及成功率、效率、首次目标、错误目标访问、无效动作和失败阶段。

这些诊断不能进入正式模型输入、训练 loss、动作选择或资格判断。若 RealNext 成功
而 PredNext 失败，说明 Predictor→Value 接口仍是瓶颈。

## 有效性与结论边界

以下情况必须 fail closed：孪生 RGB/物理状态不匹配、root 或 D4 split 泄漏、与
注册 v3 布局的 D4 orbit 重叠、私有目标/坐标/oracle 信息进入正式模型、四 arm 未
共享每 seed 的同一 Predictor、配对状态或固定分母被破坏、confirmation 被重复查看
后补训，或测试时发生参数更新。

低分、恒定策略、context collapse、某 seed 失败或 A1/A2 均未通过是有效负结果，
不得据此删样本或更换协议。

A1 通过最多支持：在受控 SwitchDoor 任务中，冻结权重的模型能从一条完整真实 L1
成功历史中复用一个目标 bit，并据此控制 L2 新布局。A2 单独通过只进一步定位历史
表示瓶颈。本轮不检验自主探索、query 内持续记忆、test-time weight learning、未知
机制推断、LLM、搜索、ARC-AGI-3 能力或通用智能。
