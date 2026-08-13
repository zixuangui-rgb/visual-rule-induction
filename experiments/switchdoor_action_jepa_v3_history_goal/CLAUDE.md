# 服务器 Claude Code 交接

先读 `EXPERIMENT_PROTOCOL.zh.md`，再读唯一机器事实源
`config/experiment.json`。完成数据、latent、五 seed 训练、selection 诊断和一次
fresh confirmation；保留 checkpoints、训练曲线、逐 episode 行与最终报告。

## 不可静默改变的科学项

- 三关 base-game、绿/蓝相反目标孪生、root/D4 split 隔离及注册数据规模。
- 孪生 game 匹配物理状态的 RGB 必须相同；私有目标、坐标、距离、oracle
  动作/路径、game/split/twin identity 不得进入模型输入。
- L1 support 必须由 oracle 路线生成后按顺序真实执行，`WIN` 来自环境；模型只看
  实际轨迹，不接收显式 plan、距离或目标标签。
- 同 checkpoint、同 L2 query 比较完整 L1 context 与全零 context；context 在
  L2/L3 内固定，真实或预测 query event 均不写入。
- Predictor 不接收 history；confirmation 中全部参数冻结且不得调用 optimizer。
- terminal Value 使用注册轮数的同步冻结 Bellman target；每个非终止 successor
  的 max 覆盖五个真实动作。预测 successor 只作 student 输入，不生成 target。
- 真实/预测 successor 采用注册的等权 loss；Value 梯度不能进入 Predictor。
- 固定训练候选；selection 只诊断，不按 arm/seed 选 epoch 或 Bellman round。
- L2 efficiency 是唯一主指标，L2 首次目标正确率为机制指标；L3 只作同 root
  另一布局的重复诊断，不视为独立样本。
- opposite-target swap 必须使用同 root 相反目标孪生的真实 L1 context；只有从
  正确目标明确翻到相反目标才计方向性翻转，未到达目标必须计 0。
- 固定动作上限、完整 episode 分母和 base-game-root paired bootstrap。
- 分数低、tie 或策略塌缩是结果，不得删 episode、换 seed 或看分后改配置。

任何改变上述内容的做法必须登记为协议偏差或新实验。

## 可根据服务器环境适配

可调整 Python/CUDA/PyTorch、V-JEPA loader、缓存和输出路径、GPU 拓扑、
microbatch、混合精度、调度、并行和不改变输入/target/评分语义的性能优化。
记录实际环境和所有有意义的偏差；不要因环境与开发机不同而改科学合同。

结论最多是：完整真实 L1 成功历史中的一个目标 bit 对 L2 新布局控制具有因果
用途。本轮不是 query 内持续记忆、在线探索、test-time weight learning、未知机制
推断、ARC-AGI-3 或通用智能证据。
