# 服务器执行 Agent 交接

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md`，再以 `config/experiment.json` 作为唯一机器
事实源。目标是适配真实服务器、完成全部注册训练和 confirmation，并输出一个能直接
决定是否进入 V5 的完整报告。

## 不可静默改变

- 五关共享 target bit 与 context、单按钮/单门/双目标物理、事实反馈和无规则文字输入；
- train/selection/confirmation 完整 root 隔离、D4 与前序 bank 不重叠、`C-Compose`
  正式面板及 `C-ID` 诊断角色；
- 每个 complete root 只分配一个 factor triple，五关 fresh layouts 均满足同一 triple，
  不得在 root 内混合 composition cell；
- `probe_cost_direction` 只能由绿/蓝 exact direct route cost 定义；布局 feasibility filter
  必须在图案分配前颜色对称地执行，不得用实际 motif/prior 条件化几何；
- 三种 context motif、其注册 prior、target twins 同观察，以及 `(p,1-p)` 训练与评分
  权重；motif 必须在每个 split、每个 exact factor triple 内按配置平衡，不得把 twins
  等权或当独立样本；
- `context_blind` 只能替换 MetaExplorer real-event visual adapter 的 motif render；真实
  canonical 环境和冻结低层 query/candidate/score/physics/action cap 必须保持不变；
- V3.3 完整报告资格重算、逐 seed checkpoint 映射和 state/controller 身份重绑定；
- V-JEPA/T7/Predictor/DualTargetValue/residual scale/cycle-aware/V3.3 history 全冻结；
  只训练配置列出的 MetaExplorer 三部分；
- 公开历史 teacher 不得读取 target bit；clairvoyant oracle 只能做可解性和上界；
- 真实事件才能更新 memory；预测事件不得写历史；每个真实 primitive action 后重规划；
- 每关首次 intent 前必须写真实 initial RGB 的 `LEVEL_START/NO_ACTION` token；该 token
  不执行环境动作、不消耗动作预算，绝对视觉内容保留而 delta 槽为零；
- real-event feature 必须使用配置唯一 T7 pooled-hidden recipe 并 detach；receipt 绑定
  T7 state、hook 和真实帧集合。不得把该 hidden 称为 V3.2.1 已资格化能力；
- 注册优化预算、三阶段次序、损失、孪生加权、固定末 checkpoint、训练 seed 和固定轮数
  DAgger；不得加入 PPO、选择最佳 epoch 或看 confirmation 后补训；
- 所有训练/DAgger candidate 使用 predicted successor；真实 event 只来自实际执行观察；
  RealNext 只属于配置注册的评估定位 panel，并须包含同目标 donor 以定位跨地图历史门；
- 所有条件、唯一变化项、selection baseline 规则、动作上限、正式 predicted 链路、固定
  分母、root/dyad bootstrap、LOSO、正控、资格门和状态优先级；
- 正/反 one-hot intent 必须从两个独立重置、状态相同的注册 L2 起点经过冻结
  Predictor/Value/cycle-aware 链形成方向与到达正控；到达相反可见目标时即使环境返回
  `CONTINUE` 也算路由到达，不得依赖 L1 或用 clairvoyant exact-path oracle 替代；
- 只运行配置注册的 panel matrix；不得扩成全笛卡尔积，也不得漏掉任一 panel 注册行；
- `history_masked` 只能描述，不能替代真实 donor、opposite 或 context 门；
- 所有注册条件不因低分或正控表现提前停止。模型差是结果，不是协议无效。

改变上述任一科学项必须记录协议偏差或建立新协议。target 泄漏、split/D4 overlap、
teacher 私读答案、twins 证据前不一致、孪生权重错误、来源身份不符、冻结参数改变、
缺失行被移出分母或 confirmation 后自适应改动均应 fail closed。

## 可以按服务器现实适配

可以调整 Python/CUDA/PyTorch 版本、兼容的 V-JEPA loader、GPU/并行/混合精度、
microbatch 与梯度累积、缓存与输出路径、Slurm/容器、日志频率和不改变 batch estimand
的性能实现。可以修复服务器上真实 tensor/API 名称，只要配置中的输入输出语义、冻结
状态、损失权重、有效 root batch 和比较预算不变，并在报告中记录。

不要求 clean Git、特定 GPU、单卡、固定绝对路径、离线缓存或额外全仓 hash。只有会
改变科学问题、信息边界、配对、分母或结论的差异才应阻断实验。

## 执行顺序

1. 生成并验证三个 split、factor/motif 独立分配、派生 reversal 覆盖、surface baseline、
   组合 cell、目标孪生和前序 bank 不重叠；
2. 读取 V3.3 report，重算资格并绑定实际 source checkpoint；
3. 缓存冻结视觉/event/candidate 特征，同时保存来源和帧集合 receipt；
4. 按配置完成全部训练 seed 的三阶段训练与固定轮数 DAgger；
5. 在 selection 只选一次最强非学习 baseline，不选择模型 checkpoint；
6. 在 fresh confirmation 完成全部注册条件、successor 模式和面板；
7. 用完整 root/dyad 固定分母计算 bootstrap、LOSO、正控、资格门和最终状态。

正式运行前先做小规模 smoke test，但 smoke 只能证明实现可运行，不能替代注册数据、
真实模型训练或 confirmation。

## 最终交付

最终报告必须包含协议/config identity、实际环境与偏差、V3.3 来源重绑定、数据 audit、
三阶段训练健康度、selection baseline、surface shortcut 诊断、全部原始行索引、context 加权核验、每项正控与
门的点估计/区间、五次 LOSO、C-ID/C-Compose/real-vs-predicted 诊断、失败
阶段和唯一最终状态。标准输出只需给出简短结论、失败项、报告路径与完整报告摘要值。

结论必须使用协议中的边界语言，不能把 context-conditioned task-family prior 外推为
开放式规则发现、ARC-AGI-3 能力或通用智能。
