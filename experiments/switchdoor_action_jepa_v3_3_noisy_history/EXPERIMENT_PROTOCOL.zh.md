# SwitchDoor Action-JEPA v3.3：跨关噪声历史 Belief 资格实验

固定数字、枚举值、模型身份、数据规模和资格阈值只以
`config/experiment.json` 为准。

## 唯一研究问题

冻结权重的模型能否从一段由目标盲策略产生的真实 L1 历史中找到目标证据，并在
进入新布局、经历一段与目标无关的真实 L2 事件后，仍用该 belief 控制 L2？

v3.2 已把问题拆成“成功画面识别目标”和“双目标 Value 控制”，但只向
BeliefHead 提供已经筛出的最终成功画面。v3.3 不增加自主探索、LLM、搜索或测试时
梯度更新，只在两者之间加入最小历史聚合器：

```text
每个真实事件的后继 RGB
        ↓ 冻结 V-JEPA + 冻结 v3.2 BeliefHead 空间池化
视觉证据 + 动作 + CONTINUE/WIN
        ↓ 可训练事件投影 + 单层 GRU
             [p_green, p_blue]
        ↓
冻结 Predictor + 冻结 DualTargetValue
        ↓
              L2 动作
```

这轮把“能否读懂一张成功画面”和“能否在噪声历史中选择并保留它”分开。若失败，
不能靠扩大环境或加入自主探索掩盖历史接口问题。

## 任务与可见信息

环境保持一个按钮、一扇门和两个可见目标。站在按钮上执行一次 `INTERACT` 后门
永久打开；进入局内正确颜色返回 `WIN`，进入另一颜色返回 `CONTINUE`。隐藏目标
颜色在 L1 与 L2 间保持不变。

正式模型只接收：

- L1 和注册 L2 前缀中按时间排序的真实动作事件；
- 每个事件的真实后继完整 RGB、动作身份和事实 `CONTINUE/WIN`；
- 当前 L2 完整 RGB 与合法动作。

模型不接收目标标签、规则文字、坐标、door bit、oracle 路线、距离、probe order、
delay、root、split、condition、twin 或 donor 身份。历史中没有合成 `LEVEL_START`
或 `NO_ACTION`，也没有 Predictor 产生的事件。

## 数据合同

### Target-blind L1 support

每个 root 同时生成两种目标孪生和两种注册目标访问顺序。L1 行为策略先用不接受
隐藏目标参数的物理 planner 到达按钮并开门，再按注册顺序访问第一个可见目标；
若真实状态为 `CONTINUE`，才访问第二目标；若为 `WIN`，立即结束 L1。去按钮之前，
策略在 L1 初态执行注册数量的同一中性循环；每次都可见移动、精确返回并在初态
无效交互，因此不会改变后续物理状态，也不读取目标 bit。

因此，策略不会因为 trainer 知道答案而直接走向正确目标。两个孪生在第一次事实
目标反馈前执行相同动作；此后的差异只来自环境真实返回的 `CONTINUE/WIN`。绿色先
和蓝色先都完整出现，避免固定访问顺序与标签混杂。

### L2 真实噪声前缀

L2 从初始状态执行配置注册的中性循环。循环包含可见移动、返回和无效交互，全部
是环境真实事件；每个完整循环都回到精确相同的 L2 初始物理状态，门仍关闭，也不
进入目标。

不同 delay 只改变已经发生的目标无关事件数量，不改变正式 query 的当前 RGB、
door state、oracle 距离或可行动作。所有历史干预复用 query root 的同一 L2 前缀。
正式 `actual_steps` 从共同 query 开始计数，预设前缀不计入效率。

训练和 selection 使用注册的较短 delay；confirmation 同时包含重叠 delay 和训练
未见的最长 delay。唯一正式判断只在注册的最长 confirmation delay 上进行，其余
长度只形成保持能力曲线。

### 划分与独立单位

train、selection、confirmation 以完整 base-game root 隔离。一个 root 的两关、
目标孪生、probe-order 变体、delay 变体和 D4 等价布局必须属于同一 split。生成器
必须确定性重放并排除配置列出的全部前序实验布局 orbit。

独立统计单位始终是 base-game root；目标孪生、probe order、delay、训练 seed、
episode 和 transition 都是 root 内重复，不得冒充独立样本。

## 冻结组件与唯一训练模块

每个注册 seed 必须一一加载对应的 v3.2 checkpoint，并冻结其中的：

- V-JEPA 视觉编码合同；
- Action-JEPA Predictor 与 residual scale；
- v3.2 BeliefHead；
- DualTargetValue。

历史中的每张真实后继 latent 独立经过冻结 BeliefHead 的空间编码与 attention pool，
得到帧级证据表示。该表示必须 `detach`，梯度不得进入任何 v3.2 组件。

唯一可训练模块是 `HistoryBeliefHead`：动作/status embedding、事件投影、单层 GRU
和二分类 readout。它只用 correct history 与 trainer-private 目标颜色做平衡交叉熵
训练。所有 target、probe order 与训练 delay 组成注册分层；每个完整 batch 按配置
从每个分层各取一行，并在一个 epoch 内无放回完整覆盖每个分层的全部训练行。

selection 只检查损失、分类、delay 曲线和接口健康度。每个 seed 固定使用注册末
epoch，不选择最好 seed、epoch 或 checkpoint。v3.2 结果是否达标是路线前提，但
不能变成根据中间性能删减 v3.3 样本的运行硬门；checkpoint 缺失、身份不符或 seed
错配则必须停止。

## 冻结闭环

在 L2 正式 query 开始前，历史模块读取一次注册历史并产生 belief。之后 belief 在
整段 L2 闭环中保持固定。对当前状态枚举全部动作：Predictor 给出候选后继，
DualTargetValue 给出绿色/蓝色分数，再用 belief 加权并执行一个真实动作。

query 中的真实事件不更新 belief，预测事件绝不写入历史；所有参数与归一化统计
冻结，不创建 optimizer，不进行 test-time learning。

## 同一 checkpoint 的历史干预

所有条件共享同一 query、Predictor、DualTargetValue 和 checkpoint。变化的只有
belief 来源：

- `correct`：当前 target 的完整真实 L1 加同一 L2 中性前缀；
- `uniform`：固定无信息 belief，是正式并发基线；
- `opposite`：仅把 L1 换成同 root、同 probe order 的相反目标孪生历史；
- `same_color_donor`：仅把 L1 换成另一 root、同 target、同 probe order 的历史；
- `reset`：删除 L1，只读 L2 前缀；无 L2 事件时按配置回退为 uniform；
- `evidence_masked`：保留 correct 的有效长度，但把首次进入任一目标起至 L1 结束的
  融合事件 token 置零；
- `win_only`：绕过 GRU，直接用冻结 v3.2 BeliefHead 读取正确 L1 的最终真实 WIN
  后继，是干净证据上限；
- `oracle`：评估器私有 one-hot belief，只定位下游上限。

donor 必须按配置把字典序相邻 root 组成互不重叠的 dyad，并固定使用 dyad 中另一个
root，不能根据结果选择。donor 效应先在 dyad 内平均两个 query root，再以 dyad 做
bootstrap，避免共享 donor 的相关样本被当成独立 root。
`evidence_masked` 保留序列长度，专门检查模型是否依赖证据内容，而不是 padding、
长度或边界位置；它既是 shortcut 诊断，也是进入 V4 的内容资格门，但不替代正式
`correct - uniform` 主比较。

## Successor 模式

`predicted` 使用冻结 Predictor 的候选后继，是正式部署条件。`real` 使用环境提供的
五个真实反事实后继，只对配置列出的条件做定位诊断。两者的 query、belief、Value
和动作预算必须相同；真实后继不得在正式条件中替代 Predictor。

## 主指标、统计与资格判断

主指标是配置注册的 L2 oracle-normalized efficiency。失败与超时记零，所有注册
episode 留在固定分母中。

正式主效应为最长 confirmation delay、`predicted` 模式下，同一 checkpoint 和
query 的 `correct - uniform` efficiency。先在每个 root 内平均目标孪生、probe
order 和全部注册训练 seed，再以 root 做 paired bootstrap。

模型只有同时满足配置中的四项规则才获得进入 V4 的资格：

1. `correct - uniform` 主效应的配对区间下界为正；
2. `opposite` 产生注册定义的方向性首次目标翻转；
3. `same_color_donor - uniform` 的 dyad-bootstrap 区间下界为正；
4. `correct - evidence_masked` 的配对区间下界为正，证明完整融合的事实证据后缀
   带来超出等长序列、停止位置与 padding 的行为收益。由于遮蔽会同时移除该后缀
   的视觉、动作和 status，本门不单独证明收益来自纯视觉，也不排除允许输入中的
   动作或 status 对判断有贡献。

方向性翻转要求 correct 首先到达 query target，同时 opposite 首先到达相反目标；
任一运行未到达目标都计零。单步分数变化、belief 分类准确率或某个 seed 的好结果
不能替代闭环资格条件。

## 失败定位

- `win_only` 良好而 `correct` 随 delay 下降：历史选择或保持失败；
- 短 delay 良好、最长未见 delay 失败：长度泛化不足；
- `correct + real` 良好而 `correct + predicted` 失败：继承的 Predictor 接口受限；
- `opposite` 不产生方向性翻转：历史内容未被因果使用；
- donor 失败：模型依赖 L1 布局或轨迹捷径；
- `evidence_masked` 仍与 correct 相近：优先排查长度、动作序列或平均策略捷径；
- oracle 与 real 已失败：先修下游 Value/控制，不修改历史模块解释。

这些都是有效结果，不允许因此删除 root、删 episode、追加训练或看过 confirmation
后改协议。

## 必须保存的结果

- 每个 root、target、probe order、seed、condition、successor mode 的闭环原始行；
- 各 delay 的 belief 概率、标签和分类诊断；
- 外部 v3.2 checkpoint、encoder、Predictor、BeliefHead、DualTargetValue 和 residual
  scale 的一一身份绑定；
- 训练曲线、固定末 epoch checkpoint、抽样 receipt 和 selection 诊断；
- confirmation 的固定网格、分母核验、逐 root 配对量、bootstrap 与 qualification；
- 失败阶段和代表性真实轨迹。

root/D4 泄漏、目标盲策略读取 target、孪生 query 不一致、L2 前缀改变 query、私有
字段进入 forward、外部 seed/身份错配、冻结组件收到梯度、预测事件进入历史、前缀
被计入正式动作数、缺失单元格被移出分母、confirmation 后补训或测试时参数更新，
均应 fail closed。

## 结论边界

阳性结果最多证明：在受控 SwitchDoor 中，经过监督训练但测试时冻结权重的历史
模块，能从目标盲真实 L1 轨迹中选择并保留一个可见目标 bit，在跨关目标无关事件后
用于新 L2 布局控制。

它不证明自主探索、未知成功条件发现、query 内在线 belief 更新、隐藏机制归纳、
test-time learning、LLM 推理、搜索、ARC-AGI-3 能力或通用智能。
