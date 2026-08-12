# SwitchDoor Action-JEPA v1 实验协议

## 研究问题

在规则和目标固定时，先预测每个动作的下一状态 latent、再用状态 Value 选动作，是否比直接从当前 latent 评价动作更有利于完成未见过的同分布布局？

本轮只测试最小视觉—动作闭环。环境中只有一个按钮、一扇门和一个绿色终点：角色站在按钮上执行一次 `INTERACT`，门永久打开；进入绿色区域即成功。模型推理时没有规则文字、目标文字、坐标或历史输入；当前 RGB 已显式呈现全部控制相关状态（包括门的开闭），所以环境对控制器是 fully observable Markov。

## 数据与信息边界

一个独立实验单位是一个完整布局 root。每个布局都满足：闭门时按钮可达而目标不可达，开门后目标可达，最短通关路线恰好按一次按钮并穿过门。环境的 `CONTINUE/WIN` 只用于终止闭环与计分，不进入动作选择模型。

为每个布局枚举所有可达非终止状态及五个动作，而非只采最优轨迹。`train / selection / confirmation` 按布局划分；walls/button/door/goal 相同的旋转或镜像等价棋盘不得因起点不同而跨 split。模型只接收由当前 RGB 得到的冻结 V-JEPA latent 和动作编号；符号状态、距离及 split 身份只用于生成标签和评分。

## 正式条件

两条主线共享相同冻结 V-JEPA、state-action transition 集、训练 seed、动作顺序及闭环预算；Value 与 Direct-Q 共享同一 cost-to-go 标签。

### Action-JEPA + Value

```text
z = E(RGB)
z_hat_next(a) = P(z, a)
score(a) = V(z_hat_next(a))
```

`P` 用一步真实 latent transition 训练，之后冻结。`V` 只用真实下一状态 latent 回归 `-oracle_remaining_actions`。推理时枚举五个动作，选择分数最高者；执行后重新编码真实 RGB，不递归 rollout。

### Direct-Q

```text
z = E(RGB)
score(a) = Q(z, a)
```

`Q` 使用与 Value 相同的 transition 样本和 `-oracle_remaining_actions` target。它是本轮强基线。

### Oracle-next 诊断

仅在评估时把每个动作的真实下一帧 latent 交给同一个 `V`。它不属于主比较：若它成功而 Action-JEPA 失败，瓶颈在 predictor；若它也失败，瓶颈更可能在视觉表示或 Value。

## 训练与评估

所有数字以 `config/experiment.json` 为唯一事实源。训练按 `layout root × transition kind` 平衡抽样，避免唯一的开门 transition 被大量 no-op 淹没。Selection 只负责选择每个组件的 epoch；不得选择最好 seed。Confirmation 只在训练与选择完成后运行。

主指标是固定动作上限内的 confirmation 布局通关率。主比较先在每个布局内跨三个注册 seed 平均 `Action-JEPA − Direct-Q`，再以布局为单位做 paired bootstrap，并同时报告每个 seed 的配对差异。该区间估计的是“固定这三个训练 seed 后，对新同分布布局的平均差异”，不表示对所有训练随机性的总体不确定性。动作效率、开门率和无效动作数为辅助指标。所有注册的 `root × seed × arm` 都保留在分母中；低分不是无效实验。

事前判定规则：paired bootstrap 95% CI 下界 `> 0` 为“注册 seed 集合下的正结果”，上界 `< 0` 为负结果，其余为不确定。正结果仍不能外推为任意训练随机性下的算法优势。

## 解释边界

本比较同时改变了预测式函数分解和额外的一步动力学训练；当前参考实现中 Action-JEPA + Value 的可训练参数和训练/推理计算量也高于 Direct-Q。因此只能回答“这套预测式控制 recipe 是否优于直接动作评分”，不能单独归因于 JEPA loss、分解方式或容量。若主实验为正，下一轮再加入 capacity/compute-matched Direct-Q 确认。训练使用 oracle cost-to-go 强监督，所以本轮也不测试目标发现、稀疏奖励学习、规则推断、历史使用、陌生机制泛化或 ARC-AGI-3。
