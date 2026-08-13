# 服务器 Claude Code 交接

先读 `EXPERIMENT_PROTOCOL.zh.md`，再读唯一机器事实源
`config/experiment.json`。完成数据生成与验证、latent 缓存、每 seed 的共享 Predictor、
四 arm 训练、selection 诊断和 fresh confirmation。保留 checkpoints、训练曲线、
逐 episode 原始行、诊断输出和最终报告。

## 不可静默改变的科学项

- 三关 base-game、绿/蓝目标孪生、root/D4 split 隔离及注册数据规模；必须重放
  配置中的 v3 生成合同，并排除其全部 train/selection/confirmation 布局的 D4 orbit。
- 孪生 game 的匹配物理状态和 RGB 必须相同；私有目标、规则、坐标、距离、oracle
  动作/路径、game/split/twin identity 不得进入正式模型。
- L1 support 必须由路线在环境中真实执行；正式 history 只来自真实观察、动作和
  `CONTINUE/WIN`，预测事件不得写入历史。
- 每个训练 seed 的四个 arm 必须共享同一个训练完成后冻结的 Predictor。
- A0 忠实复现 v3 joint Carry/Reset FQI；A1 使用原 GRU 与配对目标；A2 只把历史
  改成 L1 最终真实 WIN 后继的 49 tokens 和 candidate→evidence cross-attention；
  B 是独立、匹配预算且参数量比例受配置约束的无历史模型。A0 是在 fresh v3.1
  数据上的协议层复现，不是旧 checkpoint 的逐 bit 数值重放。
- A1/A2 的 matched-state batching、terminal-only 精确图回报、孪生差分、关键状态
  集合 margin 排序和配置中的权重、分层有放回采样比例及固定 steps/epoch 不得改变；
  训练报告必须保留每 epoch 的实际抽样覆盖与重复数。
- 精确图回报、最优集合与目标孪生身份是 trainer/evaluator 的私有强监督；只能作为
  target 和诊断，不能进入正式模型 forward。阳性结果不得写成稀疏奖励自主发现。
- 真实/预测后继按注册比例训练；预测后继不能生成图回报、写入历史或接受 Value
  梯度。
- selection 只作诊断；所有 arm/seed 使用最后一个注册 checkpoint，不选最好 arm、
  seed、epoch 或 Bellman round。
- confirmation 看分后不得更换科学配置、模型或 checkpoint 再评分；同一绑定 grid/config
  的确定性故障恢复可以记录后重跑。全部参数冻结；`PredNext` 是正式部署条件，`RealNext`
  只作诊断。
- 唯一主比较必须是同一 A1 checkpoint/query 的 correct−reset 历史干预；A1−B 只作
  改变了结构与 objective 的 secondary recipe baseline。opposite-history 翻转定义、
  动作上限、完整 episode 分母、root 配对 bootstrap 和 A1→A2 层级不得改变。
- 低分、tie、策略塌缩或某 seed 失败是结果，不能删行、补训或换 checkpoint。

改变以上任一项必须登记为协议偏差或建立新协议，不能沿用 v3.1 名称静默运行。

## 可根据服务器环境适配

可调整 Python/CUDA/PyTorch、V-JEPA loader API、缓存和输出路径、GPU 拓扑、
microbatch、混合精度、调度、并行与不改变输入、target、模型比较或评分语义的性能
实现。若实际 API 与参考实现不同，可做最小兼容修改并记录实际环境和有意义的偏差；
不要把本机路径、单卡或特定依赖内部名称当作科学硬门。

服务器可以重新生成 latent，但必须使用相同 V-JEPA source/checkpoint/预处理，先让
train/selection receipt 绑定 encoder identity 与 latent 内容；confirmation 另行缓存，
并在评分前同时绑定同一 encoder identity、冻结 checkpoint grid 和 residual scale。

最终结论最多是完整真实成功历史中的一个目标 bit 是否被功能性复用。A2 单独成功
只诊断 GRU 压缩/融合瓶颈；本轮不是自主探索、在线学习、未知机制推断或
ARC-AGI-3 证据。
