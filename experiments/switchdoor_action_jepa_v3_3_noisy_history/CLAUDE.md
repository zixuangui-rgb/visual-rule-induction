# 服务器执行 Agent 交接

先读 `EXPERIMENT_PROTOCOL.zh.md`，再读唯一机器事实源
`config/experiment.json`。完成数据生成与验证、latent 缓存、v3.2 checkpoint 绑定、
HistoryBeliefHead 训练、selection 诊断和 fresh confirmation，并保留协议要求的原始
行、receipt、checkpoint 与报告。

## 不可静默改变的科学项

- base-game root 划分、目标孪生、两种 probe order、D4 隔离和全部前序 orbit 排除；
- L1 策略不得读取目标 bit；两个孪生在首次事实目标反馈前必须执行相同动作；
- L2 prefix 只能含真实、目标无关事件，每个注册循环必须回到完全相同的 query；
- 历史只含真实 successor RGB、动作和 `CONTINUE/WIN`，不得加入私有身份、坐标、
  oracle 信息、`LEVEL_START`、`NO_ACTION` 或预测事件；
- 每个 seed 必须加载对应 v3.2 checkpoint，并冻结 V-JEPA、BeliefHead、Predictor、
  DualTargetValue 和 residual scale；只训练 history aggregator；
- 训练分层、优化预算和固定末 epoch checkpoint 不得改变；selection 不选择模型；
- confirmation 的 history 条件、donor 规则、successor 模式、正式 delay、动作上限、
  固定分母、root 内平均、donor dyad bootstrap 和四项资格规则不得改变；
- 预设 L2 prefix 不得计入正式 `actual_steps`；query 中 belief 不更新；
- 测试时不创建 optimizer、不更新参数，预测事件永不写入历史；
- 低分、collapse、某 seed 失败或 longest-delay 失败均是结果，不能删行、补训、换
  checkpoint 或看过 confirmation 后修改协议。

改变以上任一项必须登记协议偏差或建立新协议，不能继续沿用 v3.3 名称。

## 可以根据服务器环境调整

可以调整 Python/CUDA/PyTorch、兼容的 V-JEPA loader、设备和并行方式、混合精度、
microbatch、缓存、日志、输出路径、Slurm/容器，以及不改变输入、模型状态、比较或
评分语义的性能实现。环境适配应记录实际实现，不应把开发机绝对路径、特定 GPU 或
某个内部 tensor 名称当作科学硬门。

若缺少匹配的 v3.2 checkpoint 或身份不符，应报告并停止科学运行；不能在 v3.3
数据上重训替代组件。最终结论只能落在“从目标盲真实历史中选择并保留一位目标
证据”，不能写成自主探索、未知规则发现或 ARC-AGI-3 能力。
