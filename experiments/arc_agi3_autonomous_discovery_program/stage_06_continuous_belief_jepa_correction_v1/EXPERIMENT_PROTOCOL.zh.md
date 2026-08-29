# SwitchDoor Stage 6 Continuous Belief–JEPA Correction v1：正式实验协议

协议 ID：`switchdoor-stage6-continuous-belief-jepa-correction-v1`

状态：**设计冻结；正式服务器结果尚未产生。** 本机 audit、测试、exact challenge 或 smoke run 只说明
设计/实现可运行，不是冻结 Qwen/JEPA 的实验结果。

`config/experiment.json` 是 root、seed、枚举、分母、随机化、预算、bootstrap 和结果判据的唯一机器
科学事实源。本文解释研究逻辑；两者若不一致，必须先修正并重新冻结，不能运行时绕过配置。

## 1. 背景与唯一研究问题

前序证据已经回答了本阶段不再重复的三件事：Stage 3 构造了低成本 diagnostic / 高成本 execution 的
连续三关 challenge；Stage 4B 选出了相对稳定的冻结一步 P0/V2 Action-JEPA；Stage 5 证明 verified
Reader token 能在同 mapping 的独立 L3 decision cell 上改变该 JEPA 的一步动作。但 Stage 5 的
diagnostic acquisition 与 L3 cell 不是同一物理轨迹，尚未验证真实连续回路。

本阶段只问：

> 在 closed two-rule、连续三关 SwitchDoor episode 中，将冻结 Qwen Reader 经 parser/verifier 接受的
> 真实反馈 update 写入多候选 belief，并让冻结一步 JEPA 在每个真实动作后重新规划，是否比执行同一
> Reader、但阻断 update 进入 planner 的严格配对对照降低完整 episode 动作成本？

这是一个冻结系统的总效果实验。即使阳性，也不能把收益单独归因于 Reader、belief aggregation、JEPA
或 probe policy 中的某一项，不能据此声称 JEPA 的组件级因果必要性。

## 2. 冻结系统与信息流

### 2.1 连续真实回路

每个 arm 使用独立、同初态的 `SpecEpisodeEnv` clone，并连续经过 diagnostic、execution 1、execution 2。
关间只执行登记的物理 reset；episode identity、factual ledger 与 belief 不重置。每个 step 严格按以下
顺序执行：

```text
current real RGB
→ public parse
→ public geometry router 或 registered choice-state JEPA
→ exactly one real primitive action
→ next real RGB
→ append factual transition/event
→ 该 trajectory 的首次 informative real INTERACT 时，以同关最近至多 3 条真实事件调用 Reader
→ strict parse → evidence verify
→ apply or retain belief
→ replan from the new real RGB
```

Choice state 包括登记 diagnostic probe，以及 `SAME_COLOR`/`CROSS_COLOR` 两条闭集规则的 exact
reference 从当前公开状态给出不同第一动作的所有 execution states。识别这一分歧时同时查询两条候选，
不读取 belief 或环境真值。Choice state 之外，公开 geometry router 只能执行可见 goal route，或两条
候选规则完全相同的第一动作；规则相关选择只能经过登记 JEPA 接口。模型预测不能伪装成真实
observation/event，不能写入 factual ledger 或 belief。

Stage 4B 的既有 qualification 只覆盖 switch-position decision cells。本阶段会把冻结 P0/V2 部署到
fresh initial、corridor 与 post-door 的 catalog-rule forks；这是 Stage 6 新增的分布外部署要求。阳性
结果可为这套 composite controller 提供新证据；阴性结果不能单独归因于 Reader、belief loop 或 JEPA
中的某一个组件。

### 2.2 多候选 JEPA 读出

Belief 只含 `SAME_COLOR` 与 `CROSS_COLOR`。当 belief 仍有两条候选时，对每个候选分别把“当前真实 RGB
的冻结 latent、候选 primitive action、该候选 typed rule”送入同一冻结 conditioned P0 predictor，
再由冻结 V2 readout 产生 action scalar score。Controller 只对候选规则下的**标量 scores**做登记权重
聚合并选动作。

禁止平均互斥规则的 successor latents；禁止把一个候选的预测传入另一个候选；禁止用 predicted latent
继续递归 rollout。每次新 JEPA decision 都重新从最新真实 RGB 编码。Paired blind checkpoint 只用于
登记的 action-influence 机制诊断，不是一个 formal arm。资格计数只接受 belief 已由真实事件更新为
verified singleton 之后发生的 conditioned-vs-blind 动作差异；probe 前的差异只作为普通诊断。

在 diagnostic 红开关这一登记 probe point，online 与 blocked 从同一个真实 latent 分别查询两条候选的
`INTERACT` successor；只有两条冻结 successor identities 不同时才执行一次真实 `INTERACT`，否则沿公开
路线离开。该 predicted disagreement 只能触发 probe，不能更新 belief。Reactive 与 oracle 跳过这个可选
probe。本实验检验这一固定 controller，不声称它学习或实现了通用、最优 value of information。

正式运行只使用 Stage 5 配置在看见本阶段结果前已经指定的 primary-order stack：每个 Reader seed 一条，
共三条 lineage。它们不是按 Stage 5 或 Stage 6 分数挑出的最好 stacks；mapping/lineage 仍是 root 内重复
测量，不增加独立样本数。

Stage 5 qualified capsule 中标识复用组件的 source receipts 必须与当前 Stage 5 source、Protocol C、
Qwen/prompt/adapters、Stage 4/4B implementation 及全部六个 qualified stack bindings 逐项一致；仅服务器
路径和 runtime-config bytes 可适配。本阶段再从六条中按事前 primary-order 规则固定三条正式 lineage。

### 2.3 Reader 与 factual belief

- Reader 为 Stage 5 已冻结的 `Qwen/Qwen3.5-9B` + Experiment A LoRA seeds 0/1/2；
- 每条非 oracle trajectory 只在 public transition verifier 判出的**首次** informative 真实
  `INTERACT` 后调用一次；oracle 不调用；
- 完整 append-only factual ledger 跨关保留并负责 provenance，但 Reader-visible evidence window 事前固定为
  同一关内、以触发事件结尾的最近至多 3 条真实事件；query ID、prompt、token count、verifier 与 journal 都绑定
  同一窗口 bytes。该三事件上限对齐 Stage 5 shortest bridge 的两次移动＋一次交互形状；
- 不允许运行时截断或累积三关历史。三条冻结 adapter tokenizer 必须对实际 prompt tokenization 一致，
  且该有界窗口 prompt 不超过继承的 1024-token 上限；
- 每个 query 只 generate/parse/verify 一次，不 repair、不语义重试；
- Reader 输出是 typed proposal，不是校准概率，不覆盖事前 prior weights；
- 只有 parser 成功、verifier 接受且引用一条真实 decisive event 的 proposal，才能把 belief 收缩/修正为
  singleton；
- 非决定性证据、`UNKNOWN`、rejected、format error 或 timeout 均保持原 belief；该 trajectory 后续
  informative 事件不重问，因此一次失败是固定分母内的模型结果，不是重采样入口；
- `Event.implied_rule()`、隐藏 mapping、gold/future state 或 evaluator-private distance 绝不能替代 Reader
  更新 online/reactive belief；
- accepted update、失败、fallback 和未恢复都保留在固定分母。

Reader、V-JEPA、P0 predictor 与 V2 readout 均冻结，所有组件 optimizer updates 为零。

## 3. 四个 paired arms

### 3.1 `online_multi_belief_jepa`：主要处理臂

从登记的 uniform 或 skew 两候选 prior 开始。每个 choice state 对两条仍存活候选独立做 JEPA 预测并
聚合 scalar scores；首次 informative 的真实 `INTERACT` 后按 2.3 节进行唯一一次 Reader acquisition。
只有 accepted decisive update 才收缩为
singleton，下一项真实动作立即使用新 belief。失败或非决定性结果保持当前候选与权重。

### 3.2 `reader_update_blocked_multi_belief_jepa`：主要对照臂

初始 prior、环境、模型、预算、diagnostic probe rule 与一次性 Reader query policy 均与 online 相同。Reader 仍真实执行，raw output、
parser/verifier outcome 与 receipt 全部保存，但无论 proposal 是否 accepted，planner belief 始终固定为
初始 prior。它隔离“verified update 是否进入连续控制回路”的总效果，不是不给 Reader 计算预算的弱
baseline。

当 online 与 blocked 的首次决定性事件和 prompt bytes 完全相同时，两臂必须复用同一 Reader raw
receipt；若在 acquisition 前已分叉，则各自只能使用自身首次决定性事件，不能向另一臂泄漏新事实。

### 3.3 `reactive_map_jepa`：反应式诊断

起点只保留登记 prior 的 MAP singleton。Uniform prior 的 tie-break 使用事前登记且在 lineage 内平衡的
`prior_top_rule`；它与 skew 的 top assignment 使用同一 frozen assignment，并由 mapping twins 共享。
首次 informative 的真实 `INTERACT` 后仍通过同一有界 Reader window → parser → verifier 链修正，不允许
exact-event bypass，也不在后续事件重问。该臂描述
“先硬提交、再由真实反馈修正”的代价，不进入 primary contrast。

### 3.4 `oracle_singleton_jepa`：特权诊断

从起点给 evaluator-private 真 mapping singleton，其余环境、JEPA、router、cap 与 scoring 相同。它只
提供冻结动作接口在已知规则下的诊断上界；隐藏 truth 不得进入其他 arms、Reader prompt 或 formal
primary 控制流。

## 4. Population、prior 与可识别性

### 4.1 Fresh roots

Formal population 是配置从 canonical-topology-v2 公开组合流中事前选定的 64 个 Stage 6 composite
roots：从登记位置 418 开始扫描，取最先出现且 canonical `L2+L3` pair 未在该组合流前 418 个位置
出现的 candidates，再拼接固定 diagnostic challenge 并重新计算完整 composite-root D4 identity。

任何模型调用前必须完成 model-free audit：

- source positions、canonical execution pairs、composite roots 与 D4 assignments 唯一且满足上述登记排除；
- 64 个 roots 不是按 Reader/JEPA 分数、难度或失败模式挑选；
- diagnostic 可绕过且 probe 只增加登记成本，真实 effect 能区分两 mapping；
- 两个 execution levels 在 mapping twins 下均可解且初始公开观测不泄漏 truth；
- 每个 level 的 D4 transforms 精确平衡；
- exact reference 在相同连续 challenge、prior 和预算下产生登记的正 headroom assay。

Exact assay 是 challenge 可识别性的独立机制检查，不是 formal arm、不是模型结果，也不进入 1536 条
formal trajectories。它让 update-enabled 与 update-disabled exact references 都执行同一登记真实 probe，
只比较真实反馈修正是否产生连续 episode headroom；formal JEPA 是否实际触发 probe 仍由 2.2 节规则决定。

### 4.2 Prior strata

64 个 roots 事前分为等量 uniform 与 skew strata。Uniform 权重为 1/2–1/2；skew 权重为 2/3–1/3。
登记 `prior_top_rule` 在每条 lineage 内跨 roots 精确平衡，并由同一 root×lineage 的 mapping twins
共享。因此 skew twins 中一条初始 top 正确、另一条错误；系统必须在真实反馈后展现可审计的纠错，而
不是只靠平均先验碰巧正确。Uniform 的 top 仅用于 reactive tie-break，不改变 multi-belief 权重。

## 5. 独立单位、随机化与固定分母

唯一独立统计单位是 64 个 Stage 6 canonical composite roots。Mappings、lineages、arms、levels、steps、
actions、Reader calls 和 predictor calls 都嵌套在 root 内，不增加统计 `n`。

CI 与结论只描述登记的 64 个 fresh composite-pair population。L2/L3 canonical components 在不同
root 间可能复用，因此不得把结果外推为独立 L2 或 L3 topology 超总体的置信区间。

正式 roster 为：

```text
64 roots × 2 mapping twins × 3 frozen Reader/JEPA lineages
= 384 complete paired blocks
× 4 arms
= 1536 full-episode trajectory rows
```

每个 block 的四臂使用相同 root、mapping、lineage、prior assignment、物理预算和初态，但各自拥有独立
engine clone。Block order 与 arm order 使用分离的登记随机化；四个 arms 在每条 lineage 内的四个
执行位置精确平衡。不得只保留有利 mapping、lineage、prior stratum 或成功完成的 trajectory。

没有基于性能的提前停止。所有 1536 keys 均须产生一次且仅一次。Reader/JEPA invalid output、no-plan、
fallback、action cap 与 episode failure 是模型结果并按配置留在分母；OOM、进程崩溃或 key 缺失是基础
设施未完成，必须在相同 freeze 下补齐，不能伪造 penalty 或重跑低分 key。

## 6. Freeze、首次结果与服务器适配

第一次正式模型调用前，freeze 必须绑定：科学 config/source revision、64-root manifest、完整 schedule、
事前 `run_nonce`、Stage 5 qualification capsule、Protocol C freeze/score/confirmation、三个实际 Reader
adapters 与 tokenizer/prompt identity、Stage 4B qualification capsule 与 freeze/score/selection、
V-JEPA/P0/V2 和三条正式 lineages 的非路径身份。

随机 Reader 调用必须在 generate 前按稳定 scientific key 持久化 claim，并保存首次 final；finalized key
只能原样复用，从未 claim 的 key 可执行，claim 已存在但 final 缺失时必须报告 unresolved infrastructure
incident，禁止重新采样。冻结 JEPA 的 chosen action 则必须在对应真实 `env.step` **之前**写入 immutable
decision leaf；已有 leaf 只能复用，没有 leaf 表示官方 runner 尚未执行该真实动作，可以在同一 binding
下计算并先落盘。Raw journals、paths 和模型输出留在服务器。

服务器可适配 Python/PyTorch/CUDA/Transformers 版本、加载 API、attention backend、单/多卡、容器、
Slurm、batch、cache、日志和绝对路径。无需 clean Git、指定 GPU、指定卡数或固定服务器目录。任何适配
一旦改变 model inputs、冻结权重、arm 差异、roster、随机化、分母、预算或评分，就必须记为 scientific
deviation 并使用新的协议，不能静默沿用 v1。

## 7. Endpoint、统计与机制检查

### 7.1 主 endpoint

每条 trajectory 的主 endpoint 是三关连续 episode 的
`episode_penalized_primitive_action_cost`：真实执行的所有 primitive actions，包括 probe、错误动作与
恢复动作。每关 action cap 分别为该关 evaluator-private oracle shortest length 的三倍；某关未完成时该关
计 cap，后续未进入关也各计其 cap，三关之和即 full-episode penalty。失败 trajectory 保留在分母。
Evaluator-private exact oracle 只用于 model-free qualification、固定 cap 与评分，不能进入 controller。

唯一 primary contrast 是：

```text
reader_update_blocked_multi_belief_jepa cost
− online_multi_belief_jepa cost
```

正值表示应用 verified online update 节省完整 episode 动作。`reactive − online` 与
`online − oracle` 仅作预注册诊断，不替换 primary，也不在看见结果后改成 accuracy 或完成率。

### 7.2 Root-first analysis

先在每个 root/arm 内平均两 mappings 与三条 lineages，再在同一 root 形成 paired primary difference。
随后按 prior stratum 分层重采样 roots，使用登记的 10,000-draw two-sided 95% paired percentile
bootstrap。统计 n 始终为 64 roots；不能把 384 blocks、1536 trajectories、Reader calls 或 time steps
当作独立样本。

除总体 estimate/CI 外，报告三条 lineage 的 primary 方向与 min/median/max，但它们是稳定性诊断，不是
额外样本。机制资格量包括：

- model-free exact continuous challenge headroom 的登记 CI；
- accepted update 是否全部引用真实 decisive event 且 mapping 正确；
- 所有 wrong-skew online rows 是否在第一条 accepted decisive event 后恢复 singleton；
- 每条 lineage 是否至少出现一次 belief 更新后的 conditioned-vs-blind action influence；
- Reader outcomes、belief transitions、fallback、cap 和 episode failure 的有限 aggregate。

## 8. 唯一结果状态及优先级

Scorer 只能按以下优先级生成一个状态；所有性能状态都在完整 roster 后判定，不是提前停止门：

1. `INVALID_EXECUTION_CONTRACT`：freshness、泄漏、绑定、配对、固定分母、首次结果、重放或科学偏差检查
   失败；
2. `INDETERMINATE_NO_CONTINUOUS_HEADROOM`：执行有效，但 model-free exact continuous challenge
   headroom estimate 不大于零，因此 formal 系统差不可解释为可用纠错机会；
3. `ONLINE_BELIEF_UPDATE_FAILED`：真实反馈 grounding/correctness 或 wrong-skew 在线恢复机制未满足；
4. `JEPA_BELIEF_ACTION_COUPLING_FAILED`：belief 更新后的 conditioned-vs-blind action-influence
   机制未在每条 lineage 出现；
5. `VALID_NO_ONLINE_CORRECTION_GAIN`：primary estimate 不大于零；
6. `VALID_INCONCLUSIVE`：exact 与 primary estimates 为正，但任一登记 CI 下界仍不大于零；
7. `UNSTABLE_CONTINUOUS_BELIEF_LOOP`：总体 primary CI 为正，但至少一条 lineage 的 primary 方向不正；
8. `QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION`：固定分母与全部机制检查通过、exact headroom 与
   primary CI 下界均大于零，且三条 lineage 的 primary 方向全部为正。

各状态的精确布尔公式只以配置和 scorer 为准。不得手工升级状态，不能用 oracle/reactive subgroup、
单一 lineage 或截图替代 primary。

## 9. 有效性边界

以下属于执行合同无效：fresh-root/排除集破坏；private mapping、gold、future、distance 或 exact answer
泄漏；prediction 写入 factual ledger/belief；blocked 实际应用 update；online/reactive 使用 exact bypass；
错误 checkpoint/lineage；两臂在 ledger 不同后继续共享 Reader 结果；缺失/重复 keys；选择性重跑；更改
cap、endpoint、bootstrap、分母或状态规则；scientific deviation 未使用新协议。

以下是有效模型结果而不是无效：Reader 返回 `UNKNOWN`/格式错/timeout/rejected；accepted update 太晚；
online 没有恢复错误 prior；候选预测无分歧；JEPA 选错动作；fallback/cap；exact headroom 不足；primary
为零、负或不确定；某条 lineage 方向为负。它们必须由对应 result state 如实报告。

## 10. 回传边界与允许结论

服务器内部保留完整 freeze、manifest、schedule、trajectories、RGB/events、prompts、Reader raw output、
query/decision receipts、首次结果 journals、latents、checkpoints、paths、logs、score 与 bootstrap draws。
对外只允许转达 `RESULT_CAPSULE.zh.md` 定义的 scorer-generated bounded capsule、capsule SHA、简短环境
摘要及 deviation/incident 数量。由于 raw 数据不回传，接收端只能写“服务器内部 scorer 已完成登记
重放与检查”，不能写“本地独立重放通过”。

仅在最终状态为 `QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION` 时，可以声明：在本协议的 fresh、
确定性、完全可见、closed two-rule 三关 SwitchDoor 中，冻结 Reader/verifier 的真实反馈修正与冻结
一步 Action-JEPA 组成连续回路后，相对阻断同一 update 降低了完整 episode action cost，且在三条冻结
lineage 上方向一致。

无论结果多强，都不支持开放规则生成、校准 LLM probabilities、raw-RGB LLM perception、从 verifier
错误认证规则中恢复、JEPA 组件级因果必要性、多步 latent planning、联合训练、其他环境或一般
ARC-AGI-3/世界模型能力。
