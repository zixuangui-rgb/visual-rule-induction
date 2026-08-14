# SwitchDoor Action-JEPA v3.2：显式目标 Belief 资格实验

固定数字、枚举值、模型身份和判定阈值只以 `config/experiment.json` 为准。

## 唯一研究问题

模型能否从 L1 最后一次真实成功的画面中提取“绿色还是蓝色”这个目标 belief，
并用它控制相同规则但不同布局的 L2？

v3.1 把整段历史压进隐向量，再让同一个 Value 同时完成目标识别和动作评分。结果
无法证明模型真正读取了历史内容。v3.2 不增加探索、模型规模、LLM 或搜索，只把这
条链拆成两个可单独检查的模块：

```text
L1 最终真实 WIN 画面 -> BeliefHead -> [p_green, p_blue]
当前画面 + 候选动作 -> 冻结 Action-JEPA -> 候选后继
候选后继 -> DualTargetValue -> [V_green, V_blue]
最终动作分数 = p_green * V_green + p_blue * V_blue
```

## 任务、数据与信息边界

环境仍是一个按钮、一扇门和两个可见目标。站在按钮上执行一次 `INTERACT` 后门
永久打开。同一 game 中只有一个颜色会返回 `WIN`，这个目标 bit 在三关中不变。

每个 base-game root 产生绿色正确和蓝色正确两个孪生 game。二者的布局、物理状态
和 RGB 完全相同，只在进入目标后得到的事实状态上不同。L1 support 是 oracle 路线
在环境中逐步真实执行留下的成功轨迹；正式 belief 输入只取最后一个事实 `WIN`
事件的真实后继观察。预测画面永远不能写入 evidence。

trainer 可以使用目标颜色标签和完整环境图构造监督，但这些私有字段不能进入正式
forward。模型在推理时看不到目标标签、规则文字、坐标、距离、oracle 路线、图回报、
最优动作集合、root/split/twin/donor identity。

L2/L3 对完整、目标无关的可达物理状态—动作图计算 terminal-only 精确回报，因此
也覆盖到达错误目标后环境继续运行的状态。对每个目标 head，位于相应目标格的物理
状态取终局值 1，其余值由注册折扣从该目标反向传播。唯一事实奖励仍是环境的
`WIN=1`；图回报是 DualTargetValue 的训练 target，不是模型输入，也不是人工中间
奖励。

设相同物理状态为 `s`，目标为 `t∈{green,blue}`：

- `Q_t(s,a)`：动作 `a` 后的精确图回报；
- `O_t(s)`：按注册并列容差保留的精确最优动作集合；
- strict-disagreement 状态：`O_green(s) ∩ O_blue(s) = ∅`。

训练、selection、confirmation 以 base-game root 完整隔离。同一 root 的三关、两个
目标孪生和全部 D4 等价布局不得跨 split。生成器必须确定性重放 v3 与 v3.1 的完整
注册数据合同，并排除它们全部 split 的 D4 orbit；该检查不依赖服务器保留旧数据。
独立统计单位始终是 base-game root，不是 transition、episode、target、seed 或 level。

## 冻结基础组件

### V-JEPA

视觉编码器、checkpoint、预处理和池化合同与 v3.1 相同并全程冻结。服务器可以适配
loader 和设备实现，但必须记录实际 encoder identity，并保证所有条件使用同一身份。

### Action-JEPA Predictor

v3.2 不训练 Predictor。每个注册 seed 必须从对应的 v3.1 A1 checkpoint 中只读取
Action-JEPA Predictor、residual scale 和必要身份字段，建立一一映射后冻结。五个
v3.2 seed 不能共用错误 seed，也不能用新数据重训 Predictor。

若对应 v3.1 checkpoint 不存在或身份不符，应停止并报告缺失；不能在 v3.2 中悄悄
训练替代品。DualTargetValue 的梯度不得进入 Predictor，预测后继必须 `detach`。

## 两个互相独立的训练阶段

每个 seed 各训练一个 BeliefHead 和一个 DualTargetValue。两者使用独立 optimizer、
独立 minibatch 和固定末 epoch checkpoint；不能联合训练或互相反传。

### 阶段一：BeliefHead

输入是 L1 最后一个真实 `WIN` 后继观察的视觉 tokens，输出两个 logits：

```text
p = softmax(BeliefHead(z_win))
```

交叉熵标签从事实 L1 `WIN` 终局确定，只在 trainer 内使用。每个完整 batch 的绿色
和蓝色样本严格平衡；抽样方式、固定步数和优化预算由配置注册并在训练 receipt 中报告。

这个阶段明确使用强监督。它检验的是“能否从已知成功终局证据中读出目标 bit”，
不是让模型仅凭稀疏交互自行发现成功条件。

### 阶段二：DualTargetValue

Value 不接收 history 或 belief。它对每个候选后继独立输出两个分数：

```text
[V_green(a), V_blue(a)] = DualTargetValue(z_successor(a))
```

每个训练状态同时使用环境真实后继和冻结 Predictor 的预测后继，按注册权重平均。
两种后继的 target 都是从真实图计算的 `Q_green` 与 `Q_blue`；预测结果不能产生自己的
回报 target。

回归损失让两个 head 分别拟合各自图回报。方向排序损失只用于真正要求相反方向的
strict-disagreement 状态：

```text
L_green = relu(margin - max_{a in O_green} V_green(a)
                       + max_{a in O_blue}  V_green(a))

L_blue  = relu(margin - max_{a in O_blue}  V_blue(a)
                       + max_{a in O_green} V_blue(a))
```

总 Value loss 是注册权重下的图回报 MSE 与上述双向 margin loss。普通状态仍参与
回归，但不能冒充“动作必须随目标翻转”的监督。每个完整 batch 按配置平衡
strict-disagreement 与其余状态，并报告实际 draw、coverage 和重复数。

## 冻结推理

训练完成后，V-JEPA、Predictor、BeliefHead 和 DualTargetValue 全部冻结。对当前状态
枚举五个动作，按以下公式评分并只执行最高分动作：

```text
score(a) = p_green * V_green(a) + p_blue * V_blue(a)
```

并列只按注册动作顺序处理。query 内不会更新 belief，不会把真实或预测 query 事件
写入历史，也不会创建 optimizer 或进行 test-time weight learning。

## 同一 checkpoint 的十个评估单元格

所有条件共享完全相同的 BeliefHead、DualTargetValue、Predictor 和 query；变化的
只有 belief 来源或候选后继来源。

五种 belief 条件：

- `oracle`：评估器使用正确 one-hot bit，仅诊断下游上限；
- `learned`：从当前 root 正确目标的真实 L1 成功终局读取 belief；
- `uniform`：固定 `[0.5, 0.5]`，是不含目标信息的并发基线；
- `opposite`：query 不变，换入同 root 相反目标的真实 L1 成功终局；
- `same_color_donor`：换入另一 root 同颜色的真实 L1 成功终局。

`same_color_donor` 按 root ID 的字典序循环取下一个 root，不得根据结果选择
donor。它检查模型读取的是跨布局目标证据，还是当前 root 的偶然视觉相关性。

每种 belief 条件都运行两种候选后继：

- `real`：环境提供五个真实反事实后继，只作定位诊断；
- `predicted`：冻结 Predictor 提供五个预测后继，是正式部署条件。

因此这不是十个独立训练 arm，而是同一 checkpoint 的配对干预。

## 训练、Selection 与 Confirmation

- train 只训练 BeliefHead 和 DualTargetValue；
- selection 只报告 loss、分类、排序和接口健康度，不选择 seed、epoch 或 checkpoint；
- 每个 seed 固定使用注册末 epoch；
- confirmation roots 在训练和调试中不可使用，看分后不得补训或改协议再评分；
- 同一绑定数据和 checkpoint 网格的确定性工程故障可以重跑，但必须记录原因。

低分、恒定 belief、动作不翻转、某个 seed 失败或 Predictor 接口较差，都是有效负
结果，不能据此删 root、删 episode、换 checkpoint 或增加训练轮数。

## 主判断与统计单位

正式主比较是同一 checkpoint、root、target 和 L2 query 下：

```text
learned efficiency - uniform efficiency
```

两者都使用 `predicted` 后继。失败和超时的 efficiency 为零，并保留在固定分母。
每个 root 内先平均两个目标孪生和全部注册 seeds，再对 root 差值做 paired bootstrap。
该区间只描述这五个注册训练 seed 下对新同分布 root 的不确定性，不外推到任意训练
随机性的总体算法效应。

模型必须同时满足配置中的两个预注册条件才获得资格：

1. learned−uniform L2 efficiency 的配对区间下界超过零；
2. opposite-history 方向性翻转率的配对区间下界超过注册阈值。

一次方向性翻转要求：`learned` 首先到达 query 的正确目标，同时 `opposite` 首先到达
相反可见目标；任一运行没有到达目标都记零。不能用 score 变化、单步 top-1 变化或
平均效率代替这项闭环机制条件。

L3、belief 分类、same-color donor 和其余单元格均为诊断，不能替代主判断。

## 失败定位层级

按同一 checkpoint 的配对结果解释：

1. `oracle + real` 给出 DualTargetValue 与控制器的上限；若这里已差，不修改 belief；
2. `oracle` 从 `real` 到 `predicted` 的下降定位到继承的 Predictor 接口；
3. `real` 下从 `oracle` 到 `learned` 的下降定位到 belief 提取或 belief-to-value 控制；
4. `learned + real` 良好而 `learned + predicted` 明显下降，瓶颈位于正式 Predictor 接口；
5. 只有正式主比较和 opposite flip 同时通过，才支持进入多关在线历史阶段。

这些诊断用于决定下一步，不另设事后门槛，也不能从 confirmation 中挑选最好解释。

## 必须保存的结果

- 每个 root、target、seed、level、condition、successor mode 的闭环原始行；
- BeliefHead 的分类概率、标签和按 split 聚合的诊断；
- strict-disagreement 状态上的五动作、两 target head、真实/预测后继诊断；
- Predictor 身份、源 checkpoint 身份、residual scale 和参数哈希；
- 每阶段训练曲线、固定 checkpoint、抽样 receipt 和 selection 诊断；
- 固定分母核验、逐 root 配对量、bootstrap 结果和最终 qualification。

缺失或重复正式单元格、孪生 RGB/物理状态不一致、root/D4 泄漏、未排除 v3/v3.1
布局、私有字段进入模型、Predictor 身份/seed 错配、对冻结模块产生梯度、belief 与
value 联合训练、confirmation 后补训、测试时参数更新，均应 fail closed。

## 结论边界

阳性结果最多证明：在受控 SwitchDoor 中，经过显式标签监督的冻结权重模型，可以
从一次真实成功终局的视觉证据中提取一个目标颜色 bit，并用它控制新 L2 布局。

它不证明自主探索、从稀疏交互发现成功条件、读取任意长历史、跨关在线更新、未知
机制推断、test-time learning、LLM 推理、搜索、ARC-AGI-3 能力或通用智能。
