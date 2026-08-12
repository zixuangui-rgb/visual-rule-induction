# 服务器 Claude Code 交接

先读 `EXPERIMENT_PROTOCOL.zh.md`，再读 `config/experiment.json`。一次完成数据、
latent、四臂五 seed 训练、selection 诊断、fresh confirmation 和自动诊断报告。

## 不可静默改变

- 固定一按钮任务、布局 root/D4 隔离、256/64/256 划分和五个注册 seed。
- v2 confirmation 必须排除按 config recipe 重建的全部 v1 layout D4 orbit；
  done 必须来自环境 terminal/WIN，不得由 oracle distance 生成。
- 四个正式条件；共享 predictor；Matched-Q early fusion 与 5% 容量容差。
- oracle 与 terminal-only 的统一 return、gamma、同步 Bellman target 和训练预算。
- terminal Q 每轮在同一冻结 target 下跑 balanced+natural 两个 pass，以匹配
  Predictor balanced + Value natural 的 exposure。
- terminal trainer 的对象视图不得出现任何距离或 oracle_actions；max 必须覆盖
  同一状态的全部五动作。
- Value/Bellman 训练只用真实 observed successor latent；predictor successor 只供
  Action-JEPA 闭环推理与诊断。
- 所有四臂/五 seed 固定同一个 `t=20` 候选；selection 只报告不选型，
  confirmation 也不选型。
- Confirmation 数据文件预先存在但训练不得读取；科学 config 与 checkpoint grid
  哈希绑定后才编码 confirmation latent 和评分。看分后不得改变二者再评分；同一
  绑定因基础设施故障所需的确定性重跑可以记录后执行。
- 固定动作上限、完整 `root×seed×arm` 分母、layout-root paired bootstrap。
- 分数低、tie 多或策略塌缩是结果，不得因此中止或删 episode。
- 不添加历史、搜索、LLM、在线探索或新 arm。

改变这些内容必须登记为协议偏差或新实验。

## 可适配

可调整 Python/CUDA/PyTorch、V-JEPA loader API、缓存/输出路径、GPU 拓扑、
microbatch、并行、混合精度、调度与不改变语义的性能优化。训练与 confirmation
必须使用同一冻结 encoder 合同，并在最终报告记录实际环境和偏差。

交付 checkpoint、训练/selection 曲线、逐 episode 行、诊断、最终 JSON/Markdown
总结；失败结果也完整交付。

结论只限完整 predictive-control recipe 与 training regime 的比较，不能归因为
单一 JEPA loss、纯架构或在线目标发现。
