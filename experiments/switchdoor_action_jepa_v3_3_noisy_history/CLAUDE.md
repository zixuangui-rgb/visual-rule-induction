# 服务器执行 Agent 交接

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md`，再以 `config/experiment.json` 作为唯一机器
事实源。revision 2 的任务是生成并验证原注册 bank、缓存 frozen T7 两 logits、只训练
HistoryBeliefHead、完成 selection 诊断和 fresh confirmation。

## 不可静默改变

- 保留原 V3.3 root seeds、split、target twins、两种 probe order、delay、L1/L2 噪声、
  GRU 容量和训练预算；不得重采样 bank；
- 后注册不重叠必须按 current V3.3 → V3.2.1 → V3.2.2 的依赖顺序重放并核对所有
  digest、union 与 overlap，不能把后来实验追加成 V3.3 predecessor；
- L1 planner 不得读取 target；两个 twins 在首次事实目标反馈前动作必须一致；L2
  prefix 必须是目标无关真实事件并返回相同 query；
- HistoryBeliefHead 每个真实事件只接收 seed-matched frozen T7 的 green/blue 两 logits、
  action、factual `CONTINUE/WIN`、order/length；不得使用 legacy BeliefHead hidden；
- T7 只在事实 `WIN` successor 上获上游资格；非 WIN logits 是未获资格的干扰输入，不得宣称
  已获单帧证据资格；
- `evidence_masked` 对目标后缀、`win_gated` 对非 WIN 事件逐事件执行
  `[g,b] → [m,m]`、`m=(g+b)/2`；不得使用固定零向量；二者都必须保留 action、
  status、order、valid length 和 logits common mode；
- V-JEPA、T7、Predictor、DualTargetValue、residual scale 全冻结；只训练 history
  action/status embedding、event projection、GRU 和 output；checkpoint schema 必须是 v2；
- V3.2.2 final confirmation report 是唯一上游资格事实源；必须从完整 metric/CI/LOSO
  重算全部门、qualified/status 和 T7 读出门，再将每个 seed 的 reader/controller
  receipt 与实际文件重绑定；
- 所有闭环只用配置中的 exact cycle-aware selector；每个 episode/condition/mode 清空
  action-count memory，只有真实执行动作才能写 count；不得回退 greedy 或调参；
- 固定末 epoch checkpoint；selection 不选 seed/epoch/checkpoint；confirmation 后不补训；
- 只有 confirmation 可产生资格结论；train/selection 只描述性。正式 predicted/最长
  delay、共同 query、动作上限、固定分母、root 内平均、donor dyad percentile
  bootstrap 及 `[0.025,0.975]` 分位数、fresh/oracle 正控、四个历史门和五次 LOSO
  点门不得改变；
- query/predicted 事件不更新 belief；prefix 不计入正式 `actual_steps`；测试时不更新参数。

改变以上任一项必须登记协议偏差或建立新协议。低分、collapse 或门失败是结果，不能
删行、换 seed/checkpoint 或改阈值。

## 可以适配

可以调整 Python/CUDA/PyTorch、兼容的 V-JEPA loader、设备/并行方式、混合精度、
microbatch、缓存、日志、输出路径、Slurm/容器，以及不改变输入、参数状态、配对或
评分语义的性能实现。记录实际环境和有意义的偏差。

只需三类上游路径：V3.2.1 reader checkpoint 目录、V3.2 controller checkpoint 目录、
V3.2.2 final confirmation report。不要增加对 V3.2.1 源码目录、selection receipt 或旧
confirmation report 的运行依赖。

最终报告必须保存原始 classification/episode 行、五个 seed 的上游身份、冻结前后
摘要、训练与采样 receipt、fixed denominator、bootstrap/LOSO/status、bank replay
摘要和失败阶段。结论只能落在注册的噪声历史选择与保持能力，不能外推到自主探索、
未知规则发现或 ARC-AGI-3。
