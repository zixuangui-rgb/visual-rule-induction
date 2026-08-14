# 服务器 Claude Code 交接

先读 `EXPERIMENT_PROTOCOL.zh.md`，再读唯一机器事实源
`config/experiment.json`。完成数据生成与验证、latent 缓存、外部 Predictor 绑定、
BeliefHead 与 DualTargetValue 的独立训练、selection 诊断和 fresh confirmation。
保留 checkpoints、训练曲线、抽样 receipt、逐 episode 原始行、接口诊断和最终报告。

## 不可静默改变的科学项

- 三关 base-game、绿/蓝目标孪生、root/D4 split 隔离和注册数据规模；生成器必须重放
  配置中的 v3 与 v3.1 合同，并排除它们全部 split 的 D4 orbit。
- 孪生 game 的匹配物理状态和 RGB 必须相同。目标标签、规则、坐标、距离、图回报、
  最优集合、oracle 路径和各种 identity 不得进入正式模型 forward。
- BeliefHead 只读取 L1 最终事实 `WIN` 事件的真实后继 tokens；目标颜色只作
  trainer-private 交叉熵标签。预测事件不得成为 belief evidence。
- 每个 seed 必须从配置绑定的 v3.1 A1 checkpoint 加载对应 Predictor。只加载并冻结
  Predictor、residual scale 和必要身份；v3.2 不得重训、替换或跨 seed 错配。
- DualTargetValue 只读取候选后继并输出两个目标分数。真实/预测后继的 target 都来自
  terminal-only 真实图回报；预测后继必须 detach，不能生成 target 或接受梯度。
- BeliefHead 与 DualTargetValue 必须分开训练、使用不同 optimizer，彼此不反传；
  V-JEPA 和 Predictor 始终冻结。
- 只有 `O_green ∩ O_blue = ∅` 的状态使用注册的双向跨目标集合 margin。每 batch 的
  类别/状态分层比例、真实/预测 loss 比例、固定步数和预算不得改变，并报告实际抽样。
- selection 只作诊断；每个 seed 固定使用注册末 epoch，不能选择最好 seed、epoch、
  checkpoint 或诊断单元格。
- confirmation 中五种 belief 条件与两种 successor mode 必须使用同一 checkpoint。
  `oracle` 和 `real` 只作诊断；正式条件是配置注册的 learned + predicted。
- same-color donor 必须按 root ID 字典序循环取下一 root，不能根据表现选择。
- 主比较、opposite flip 定义、动作上限、完整 episode 分母、root 内平均和 paired
  bootstrap 不得改变。看过 confirmation 后不得补训或改协议再评分。
- 测试时全部参数冻结，不更新 belief，不把 query 事件写入历史，不创建 optimizer。
- 低分、tie、belief 塌缩、动作不翻转或某 seed 失败是结果，不能删行或追加训练。

改变以上任一项必须登记协议偏差或建立新协议，不能继续沿用 v3.2 名称静默运行。

## 可根据服务器环境适配

可调整 Python/CUDA/PyTorch、V-JEPA loader API、设备与并行方式、混合精度、
microbatch、缓存、日志、输出路径、Slurm/容器和不改变输入、target、梯度边界、比较
或评分语义的性能实现。若参考 API 与服务器不兼容，可做最小修复并记录实际环境和
有意义的偏差；不要把本机路径、单卡或依赖内部名称当作科学硬门。

若缺少绑定的 v3.1 Predictor checkpoint，先报告缺失并停止科学运行；不能把在 v3.2
数据上重训 Predictor 当作环境适配。最终结论只能落在“受监督成功终局目标 bit 的
提取与新布局控制”，不能写成自主探索、在线学习或 ARC-AGI-3 能力。
