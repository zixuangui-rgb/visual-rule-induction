# SwitchDoor J7 matched predicted-latent insertion 实验协议

## 1. 背景与唯一问题

J6 已经证明：冻结 V-JEPA 的 observed latent 经过监督训练的 projector 后，可以让
冻结 LLM 在 SwitchDoor 上恢复一部分隐藏规则。J7 不再训练接口，而是在这个已冻结
工作点上插入既有 J2f action-conditioned predictor。

唯一主要问题是：

> 对同一道 query，把真实 Q1、Q2 latent 换成冻结 predictor 生成的 Q1、Q2
> latent，会使隐藏规则恢复的反事实 edge exact 损失多少？

这是 J6 结果解盲后设计的 matched follow-up。复用的 128 个 J6 confirmation roots
不是全项目意义上的新 untouched holdout，因此本轮估计的是固定接口在该 panel 上的
插入效应，不是一次新的最终泛化确认。

## 2. 被冻结的链条

以下全部冻结，J7 不进行任何新训练、早停或 checkpoint 选择：

- V-JEPA encoder 与 `[49,768]` pooling 合同；
- 三个 J2f predictor checkpoint；
- J6 已选出的 `projector_only, epoch 3` 三个 final checkpoint；
- J6 的 Qwen3.5-9B、prompt、soft-token 布局与四候选条件似然 scorer。

J7 正式分数不能用于挑 seed、换 prompt、重训接口或只补跑错题。

## 3. 数据与信息流

复用 J6 confirmation 的 128 个 root。每个 root 共享同一地图并含 C0–C3 四条规则，
共 512 个 sample；统计独立单位是 root，不是 512 个 sample，也不是 9 个技术 seed
组合。

每个 root/rule 有两个 reset episode：

```text
support: H0 --INTERACT--> H1 --INTERACT--> H2
query:   Q0 --INTERACT--> Q1 --INTERACT--> Q2
```

support 与 query 位于相反颜色的开关上。完整 support 和完整 observed query 必须各自
唯一确定规则；同一 root 内 C0–C3 的 Q0 必须相同。

信息隔离：

- 在三个 query 条件中，H0/H1/H2 只进入 predictor，用于一次性编码 history
  context；`observed_support` 是唯一例外，它不调用 predictor，而是将 H0/H1/H2
  直接交给 projector+LLM 以复现 J6；
- projector+LLM 始终只接收当前条件明确规定的三个 latent；
- LLM 不得收到 RGB、state/probe 文本、gold、C0–C3、ID、路径、condition 名称或
  scorer metadata；除 `observed_support` 外不得收到 support latent；
- gold Q1/Q2 只可进入 observed/teacher-forced 条件与 scorer，绝不能进入 open-loop
  递推。

## 4. 四个条件

### 4.1 observed_support

LLM 输入 `[zH0,zH1,zH2]`。这是原 J6 输入的复现和 support/query 域偏移诊断，不是
主参照。

### 4.2 observed_query

LLM 输入 `[zQ0,zQ1,zQ2]`。这是 predictor 插入效应的唯一主参照。

### 4.3 teacher_forced_query

LLM 输入：

```text
[zQ0, zQ1, P(context,zQ1,INTERACT)]
```

它只在第二步插入一个从真实 Q1 出发的预测，用于估计第二步单步预测的影响。

### 4.4 open_loop_predicted_query

LLM 输入：

```text
Q1_hat = P(context,zQ0,INTERACT)
Q2_hat = P(context,Q1_hat,INTERACT)
[zQ0,Q1_hat,Q2_hat]
```

第二步必须消费自身第一步预测。predictor 在两步中复用同一个 support context，因为
两次动作都是依赖隐藏规则的 `INTERACT`。

三个 query 条件共享相同 sample、Q0、动作文本、prompt、projector、LLM 与 scorer；
observed support 使用 H0，但仍共享 sample、动作、prompt、projector、LLM 与 scorer。
禁止使用语义不一致的 `[Q0,Q1_hat,P(context,Q1_observed)]` 混合轨迹。

## 5. 技术重复与推理预算

三个 predictor 与三个 J6 projector 没有天然 seed 对应关系，因此 predicted 与
teacher-forced 条件执行完整 `3×3=9` crossing。observed 条件与 predictor 无关，每个
projector 只计算一次。

正式 cell 数：

- observed_support：3；
- observed_query：3；
- teacher_forced_query：9；
- open_loop_predicted_query：9。

每个 cell 固定 128 roots × 4 rules = 512 sample，并对四个 canonical rule JSON 计算
mean conditional log-likelihood。缺失或非有限值不能从分母移除；应修复基础设施后补齐
同一个冻结 cell。

## 6. 指标和统计

主指标沿用 J6：`root_macro_single_factor_edge_exact`。每个 mapping/response edge 的
两端都必须完整规则正确才通过。关键次指标为 `root_macro_full_rule_exact`；另报告两个
字段 exact、混淆矩阵、预测分布、九个 cell 以及 predictor/projector 边际变化。

对每个 root，主差定义为：

```text
mean_{3 predictor × 3 projector}(open_loop edge)
- mean_{3 projector}(observed_query edge)
```

然后对 128 个 root 求均值，以 root 为单位做 5,000 次 paired bootstrap，报告 95% CI。
full-rule 使用相同聚合。technical seed 只是固定 nuisance panel，不能被当成独立样本。

主比较：

```text
open_loop_predicted_query - observed_query
```

诊断比较：

- `observed_query - observed_support`：query 域偏移；
- `teacher_forced_query - observed_query`：第二步单步插入；
- `open_loop_predicted_query - teacher_forced_query`：替换第一步并传播误差的额外影响。

同时报告不增加 LLM 调用的 latent 诊断：Q1/Q2 MSE、相对复制 Q0 的轨迹 R²，以及在同
root 四条真实 observed query 轨迹间做 nearest-retrieval。后者是使用真实候选轨迹的
privileged oracle-style 诊断，并不是可部署的普通 decoder。若 retrieval 已下降，说明
predictor 丢失了规则相关信息；若 retrieval 仍高而 LLM 下降，可以优先检查 predicted
latent 与 J6 projector 的分布/接口不匹配；高 retrieval 本身不能证明 LLM 能读出这些
信息。所有诊断必须保存逐题误差与四候选距离，正式 summary 从这些绑定 rows 现场复算，
不能只信任报告中的汇总值。

## 7. 有效性检查与无性能门

以下情况使实验无效，必须修复后补齐：

- root quartet、support/query reset、相反开关、Q0 共享或唯一可解性被破坏；
- open-loop 偷看 observed Q1/Q2，或第二步没有消费 Q1_hat；
- 任一条件改变了 sample、动作、prompt、候选、checkpoint 或分母；
- support、RGB、probe/state、gold、ID/path 泄漏进 LLM；
- 使用了错误 encoder/predictor/projector/LLM，或 J7 中发生训练/选择；
- 3×3 crossing、512 行、四候选分数不完整或出现非有限值；
- bootstrap 没有以 128 个 root 为重采样单位。

分数低、类别 collapse、某个 seed 很差或 CI 跨零都是有效结果，不是停止条件。本实验
没有硬性能门，也没有预注册非劣界值；CI 跨零不能被解释为“等价”。

## 8. 结果解释边界

- observed query 自身若接近猜测地板，小差值不能证明 predictor 无损；
- open-loop 相对 observed 显著下降，只说明当前固定 J2f→J6 组合的插入损失；
- teacher-forced 与 latent retrieval 用于定位“仅末步单步插入”与“替换第一步并让
  误差传播后的完整 open-loop 联合影响”，但不能单独分离纯递推误差，也不是新的训练
  目标；
- 即使 open-loop 表现良好，也只覆盖固定 SwitchDoor 四规则、observed support、两次
  INTERACT 和短程 open-loop；
- 不能由本轮推出一般 MOVE/action conditioning、规划、JEPA 优于其他 encoder、未知
  DSL、EM/BoLT 或 ARC-AGI-3 能力。

## 9. 科学固定项与工程适配项

不可改变：数据 panel、四条件、冻结 artifact、3×3 crossing、可见信息、四候选 scorer、
固定分母、root 聚合、主比较和声明边界。

允许适配：CUDA/PyTorch/Transformers 版本、单多卡、并行/批处理、模型加载兼容 API、
路径、缓存、容器、调度器与日志。等价适配应在最终 Markdown 记录，不得静默改变科学
语义。
