# Stage 4B 稳定规则条件 Action-JEPA 选型实验协议

## 1. 背景与唯一问题

Stage 4 的 oracle-rule predictor 在平均首动作上高于 blind，但收益主要由单个训练
seed 贡献；直接 latent nRMSE 没有稳定优于 blind，预测规则差异也明显小于真实差异。
同时，真实 successor latent 经旧 Value 的首动作 ceiling 未达到登记门槛。

本轮只回答：在同一个冻结 V-JEPA 表示与一步 successor 接口中，是否能从有限的
预登记候选中选出一个在新初始化和新 topology roots 上稳定的 predictor 训练方法及
readout。正结果只资格化这一完整 pipeline，不宣称某个单独技巧具有普适优势。

## 2. 为什么不做多步 rollout

注册的 exact H1 robust potential 已在旧 Stage 4 全部决策格中复现 gold。本包还会在
所有 fresh confirmation 决策格上重新执行同一 preflight。只要 exact H1 仍充分，递归
预测就只会加入训练分布外 rollout 和累计误差，不能帮助分离 predictor 与 readout。

只有未来出现以下任一观察，才另立多步协议：exact H1 无法唯一选择 gold 而 exact
H2/H3 可以；或合格的一步首动作系统在真实闭环中仍循环。本协议禁止递归 rollout。

## 3. 固定模块与输入防火墙

- 环境、物理、动作顺序、渲染器和 frozen V-JEPA encoder 完整继承 Stage 4；
- predictor 只接收当前 V-JEPA latent、候选动作 ID 和 typed rule condition；
- scalar readout 只接收单个真实或预测 successor latent，部署时每个动作独立评分；
- blind predictor 与同候选 oracle predictor 等结构、等容量、等初始化、等顺序、等
  update、等 loss，唯一差别是所有 rule ID 均为 `blind_constant`；
- exact state、gold、未来帧、距离和 nearest-successor projection 不得进入 learned
  inference。

未来 latent 只作为监督目标；预测 successor 不得写入真实历史或规则 posterior。

## 4. 开发筛选

### 4.1 Predictor 递进候选

P0 完整复现 Stage 4 broadcast-add、带替换平衡采样和 absolute residual MSE。P1 只把
采样改为 rule-twin 成对、每 epoch 无放回完整覆盖，并使用确定性 row loss weight。
P2 在 P1 上加入 train-only scale 标准化的 rule-delta loss。P3、P4 是 P2 的两个并列
条件注入候选：独立 action/rule tokens 与每 Transformer block 的 FiLM；P4 不叠加
condition tokens。

所有候选保持相同 hidden size、层数和 attention 规模。本轮不搜索宽度、深度、
learning rate 或 loss 权重。P0/P1/P2 的同 seed 初始 state 必须相同；P3/P4 形状不同，
只把 seed 当共同 block，不声称 tensor 级配对。

### 4.2 Paired loss

每个 pair 固定为相同 current latent 和 action 下的 same/cross 两行。absolute loss 继续
约束各自真实 successor。P2–P4 额外最小化预测 twin 差分与真实 twin 差分；差分 scale
只由 train informative pairs 计算。neutral pairs 的真实差分为零，但仍进入差分 loss，
用于惩罚伪规则效应。Blind 使用完全相同的 paired target 与 loss。

### 4.3 Readout 候选

V0 是旧 `gamma^robust_distance` pointwise MSE；V1 回归 train-only 标准化的负 raw
robust distance；V2 用五个真实 successor 的 listwise cross-entropy 训练。三者部署时
都是同一个 `latent -> scalar` 接口。V2 不能使用跨动作 attention、动作位置、当前状态
或规则。

Readout 只根据真实 successor 上的开发首动作排序选出，不能读取 predictor 输出。

### 4.4 稳定化细化

结构初筛后，只对事前规则选出的 predictor 结构增加一组优化候选：linear warmup、
cosine decay、gradient clipping 与 EMA。基础/稳定化训练只允许比较登记 epoch 和
raw/EMA 权重。该自适应步骤完全发生在开发数据上，规则在执行前固定。

## 5. 数据与信息隔离

训练固定复用 Stage 4 train roots。Stage 4 validation 和已经查看过的 confirmation
永久降级为 development；它们不再支持正式结论。

锁定选型后才确定性 materialize fresh confirmation JSONL/RGB。锁定前允许代码在内存中
重建事前固定 registry 并输出不含 root identity 的 exact-H1 aggregate preflight；该预检
不得读取 learned score、不得持久化 fresh 样本，也不得进入选择。所有旧协议和 Stage 4 四个 split 的
canonical D4 orbit 均进入排除 union。现有 L2 fork-qualified orbit 已被该 union 用尽，
因此本轮 confirmation 使用新的 L3 orbits，声明边界也只覆盖 L3。根只按 exact
可解性、两处 unique rule forks 和 causal-cube 合法性筛选，禁止按任何 learned 分数、
难度或效应替换。

生成后同时检查 canonical orbit 与 exact decoded-RGB 不重叠。Selection lock 前若已经
materialize confirmation，正式执行无效。

## 6. 重复、阻断与伪重复

开发阶段把 initialization seed 和 data-order seed 分开。每个 initialization × order
是一个 complete block，包含同候选 oracle/blind 两臂。正式确认使用全新的初始化、
顺序和 readout seeds。

所有确认 job 都复现开发阶段登记的 40-epoch 训练 horizon，再由 selection lock 读取登记的
epoch 20 或 40 checkpoint；即使选中 epoch 20，也不能把 stabilized scheduler 压缩成
20 epoch 后重训。

环境泛化的独立单位是 canonical topology root；优化稳定性的独立维度是 initialization
seed。action、mapping、visual twin、context 和 order/readout seed 是嵌套或交叉的重复
测量，不能当作新的独立样本。正式 CI 先在 root × initialization-seed 上形成矩阵，再
分别重采样两维。

GPU、时间段和 scheduler 是环境 nuisance。服务器应在 job block 内随机化运行顺序，
并尽量把条件分散到 GPU/时间块；这些记录不改变科学 job identity。

## 7. 开发选择规则

Predictor 先比较 latent 机制，不使用最终 planner action 挑结构。每个 initialization
seed 先平均两个 order seeds，再判断 oracle 是否同时改善 informative absolute nRMSE、
rule-delta nRMSE 和 decoder-free assignment，且 neutral 不超出登记非劣界、state 与
five-action assignment 不坍缩。候选按正向 seeds 数、最差 seed 的 delta nRMSE、最差
assignment delta、平均 absolute nRMSE、复杂度和固定 ID 依次排序。
精确同分时再固定偏好 registered optimizer、较早 checkpoint、raw 权重，最后才按 ID；
不得用路径顺序破同分。

Readout 按最差 readout seed 的 real-next 首动作准确率、平均 gold-MOVE 准确率、复杂度
、较早 checkpoint 和固定 ID 排序。若没有候选达到 development eligibility，仍按同一排序选第一名并完成
fresh confirmation，同时明确标记不合格；性能不能成为停止整个实验或隐藏负结果的
理由。

## 8. 锁定确认与主要估计量

确认完整交叉 baseline/selected predictor、baseline/selected readout 与 oracle/blind rule
arm。唯一 primary estimand 是：

```text
[(selected predictor + selected readout) oracle − blind]
− [(P0 predictor + V0 readout) oracle − blind]
```

每个 root × initialization seed 内先平均 order 和 readout seeds，再进行 crossed
root-seed percentile bootstrap；同时逐 order seed 与逐 readout seed 报告主要效应方向，
所有登记 order seeds 及至少五个 readout seeds 必须为正才可称为稳定。还必须报告
selected oracle−blind、real-next ceiling、
oracle/ceiling、latent nRMSE 与 assignment、neutral ratio、state/action assignment、
gold-MOVE 错误、false-INTERACT 和 score margins。

模型非有限输出保留在固定分母并计错，并使本次结果不能进入完整合格状态；缺少登记行、重复 key、数据/检查点/receipt
绑定破坏、split 泄漏或科学偏差使执行无效。模型分数低或恒猜是结果，不是执行无效。
每个指标的 root 覆盖由绑定 transitions 推导并逐字段核对；train-only scale 在 selection lock
时从冻结 rows/latents 重算，readout 训练分母也从 unique successors 或 decision cells 推导。
Confirmation freeze 必须实际读取并校验全部登记 checkpoint，而不只是最终选中的 checkpoint。

## 9. 辅助诊断边界

Nearest-successor reference 把 predicted latent 投影到同 cell 的真实 successor 等价类，
再用 exact distance 选动作。它是 evaluator-private privileged diagnostic，不能进入训练、
selection 或 planner。Direct policy 只收 current latent 与 rule，判断表示是否支持判别式
动作；其阳性不能证明 JEPA dynamics。

## 10. 结果状态

状态按固定优先级生成：执行合同无效；readout 未解决；动作增益但 predictor 机制为负；
正向但 seed 不稳定；predictor 阳性但 bridge 未修复；完整稳定合格；否则为有效但没有
稳定升级。具体阈值和枚举以机器配置为准，全部是结论资格规则，不是启动硬门。

## 11. 服务器回传与声明边界

服务器内部保留 raw JSONL、root/frame identity、RGB、latents、checkpoints、日志和
bootstrap draws。只回传 development 与 confirmation 两个有限 JSON capsule，其中含
身份摘要、固定分母、候选聚合、seed 稳定性摘要、CI、mandatory supports 和结果状态。

即使全部通过，也只能声称：在冻结 V-JEPA 表示和 fresh SwitchDoor L3 topology orbits
上，选出的 one-step rule-conditioned JEPA pipeline 达到了本协议的稳定资格。不得外推
到一般世界模型、递归规划、开放规则发现、LLM 或 ARC-AGI-3 能力。
