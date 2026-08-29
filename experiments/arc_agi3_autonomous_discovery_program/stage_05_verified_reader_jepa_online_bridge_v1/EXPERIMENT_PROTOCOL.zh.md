# Stage 5：Verified Reader → JEPA 在线桥接实验协议

## 1. 唯一研究问题

本实验只检验一件事：面对含延迟和无信息干扰的真实观测历史，冻结的 Qwen Rule
Reader 能否在获得一条新的真实反馈后重新读取历史，产出经证据校验的 typed rule，并让
冻结的 Stage 4B Action-JEPA 相对其严格配对的 blind checkpoint 降低后续动作代价。

本轮不是新的 Reader 训练、JEPA 选型或主动探测实验。它把已经分别完成资格化的组件按
冻结接口连接起来，验证尚未被前序实验覆盖的“反馈后 Reader 更新 → verified belief →
JEPA 条件路由 → 动作收益”。机器可判定的枚举、种子、分母和阈值只以
`config/experiment.json` 为准；本文解释这些规则为何存在，不维护第二份数字表。

## 2. 冻结架构

### 2.1 Rule Reader 与 belief

- Reader 是冻结的 `Qwen/Qwen3.5-9B`，分别加载 Experiment A 的 LoRA adapter seed
  0、1、2；不更新任何权重；
- Reader 只接收由真实 RGB 观测和真实动作形成的公共 factual event ledger，输出沿用既有
  严格 JSON schema；解析只做一次，不 repair、不自由补全；
- 非 `UNKNOWN` proposal 必须经过既有 evidence verifier。只有被接受的 typed mapping
  才能进入 belief；
- `UNKNOWN`、格式错误、超时、拒绝或缺失输出都保持未知，并路由到同一 JEPA stack 的
  paired blind checkpoint；它们是模型结果，不是可删除样本；
- Qwen 臂的反馈更新只能来自“加入真实新事件后再次调用 Reader → parser → verifier”。
  禁止用 `Event.implied_rule()` 或隐藏标签替 Reader 修正 belief；该确定性函数只允许用于
  `exact_online_event_jepa` 对照。
- Reader 资格前提必须同时绑定 Protocol C 的 immutable freeze、正式 score 与
  `PROTOCOL_C_CONFIRMATION_COMPLETE` receipt；receipt 必须逐 hash 连接实际 freeze/score、
  完整 execution receipt、phase journal 与固定分母，不能用一份字段形似正向结果的手写 score
  代替既有正式执行。
- 输入 token budget 必须用三个实际 adapter 目录随附的 tokenizer 分别计算；同一登记 prompt
  的 token IDs 三者必须完全相同。禁止用 base-model tokenizer 或估算长度替代实际推理
  tokenizer；正式 scorer 在加载 JEPA 前逐调用重算并要求与 acquisition 精确一致。

### 2.2 Action-JEPA

使用 Stage 4B 已选定并冻结的 P0 predictor 与 V2 readout。正式运行绑定 6 个 JEPA
stack：3 个 initialization/readout block 与 2 个 data-order block 的完整交叉。每个 stack
都必须同时绑定 rule-conditioned 与严格配对的 `blind_constant` checkpoint；二者的结构、
初始化、数据顺序、训练预算和 readout lineage 必须一致。

部署时，JEPA 只接收当前冻结视觉 latent、候选 primitive action，以及已验证的 typed rule
或 `blind_constant`。预测 successor、预测规则、gold action、exact state、未来帧和距离均
不得写入 factual ledger 或 belief。Reader、V-JEPA、P0 和 V2 的 optimizer updates 全部为
零。

正式 acquisition runner 必须同时写出与 acquisition JSONL 字节绑定的 Reader execution
receipt。它逐 seed 记录每次实际调用的 event、prompt、raw-output 和 worker-load 摘要，以及
冻结 decode budget；scorer 逐调用对齐 acquisition 内的 Reader receipt。只有“模型文件存在”
或“worker 加载过”不足以形成有效结果。这里是官方 runner 的可审计 attestation，并不是在
接收端重新调用 Qwen，也不是对恶意服务器的密码学证明。

正式 decision runner 同样必须在每次 predictor/readout 调用前持久化稳定 key 的 claim，并在
得到结果后持久化首次 decision row；最终 decision execution receipt 同时绑定完整 raw
decision JSONL 与逐 key claim/final。Scorer 在重新加载 JEPA 前先验证该 receipt，不能由一个
只证明 checkpoint 曾加载的文件替代。模型返回的 `invalid_model_output` 是必须 finalized 并
复用的首次结果，不能借重启挑选另一次输出。

## 3. 两个面板的角色

### 3.1 Bridge：6-cell interface census

Bridge 的 6 个 census cells 是 2 个 mapping-specific physical states × 3 个 Reader lineages；
每个 lineage 固定使用登记的一个 JEPA order stack。它检查同一个 verified mapping 是否稳定
路由到对应 conditioned checkpoint，未知状态是否稳定路由到 paired blind，动作顺序、
checkpoint lineage 和输出 schema 是否一致。它们不是 6 个独立环境样本。

它是有限接线 census，不是随机样本，不产生正式 CI，也不与 64 个 roots 合并。低准确率是
诊断结果；泄漏、错路由、错 checkpoint 或输出合同破坏才是执行无效。Bridge 不能单独支持
Reader 或 JEPA 的行为收益声明。

### 3.2 Delayed：唯一正式行为面板

正式面板使用 64 个 fresh L3 canonical topology roots。它们必须与登记的旧数据和 Stage 4B
confirmation roots 在 canonical orbit 上不重叠，并且只按事前规则生成，不能按模型分数或
难度替换。

每个配对 block 的四臂共享完全相同的真实 diagnostic acquisition prefix、真实 probe 动作和
probe 后观测。无信息/干扰前缀后先记录 pre-feedback Reader 状态；执行登记的真实 probe 并
追加 factual event；再进行 post-feedback Reader 调用。所得 typed token 在相同 mapping 下
传入一个事前登记、独立生成的 fresh L3 counterfactual decision cell，四臂共享该 cell。JEPA
不选择 probe，也不参与 acquisition。Diagnostic acquisition endpoint 与 L3 cell 不是物理连续
episode，本实验不声称跨关导航或连续闭环轨迹；它只隔离“相同证据产生的 rule token 是否被
冻结 JEPA 接口利用”。

每个 root 只使用一个事前登记且满足 Stage 4B 接口资格的 decision cell。两种 mapping、
Reader seed 和 JEPA stack 都是 root 内的配对或重复测量。64 个 canonical L3 roots 是唯一
独立实验单位；不得把 action、mapping、prompt、模型调用或 stack 当作额外的独立样本。

## 4. 四个配对实验臂

| 实验臂 | 规则来源 | JEPA 路由 | 作用 |
| --- | --- | --- | --- |
| `oracle_rule_from_start_jepa` | 隐藏真 mapping，仅供 evaluator | rule-conditioned | 特权上界与接线对照 |
| `exact_online_event_jepa` | probe 后由真实 event 的确定性含义更新 | rule-conditioned | 可达 headroom；不是 LLM 证据 |
| `qwen_online_verified_jepa` | pre/post 两次冻结 Reader，且 proposal 必须被 verifier 接受 | accepted 时 conditioned，否则 paired blind | 主要处理臂 |
| `reader_output_blocked_blind_jepa` | Reader 输出照常保存但对 planner 屏蔽 | 始终 paired blind | 主要基线 |

Qwen 与 blocked 臂必须共享同一次 Reader 原始调用，避免把采样噪声误当作处理差异。Blocked
不能用两个 conditioned branches 的平均、投票或混合代替 blind。Oracle 和 exact 的隐藏信息
不得进入 Qwen/blocked 的 prompt、event、latent 或控制流。

## 5. 随机化、阻断与固定分母

每个 root × mapping × JEPA stack 是 complete paired block，包含同一 acquisition 和
decision cell 下的四臂。root 到登记 history template 的分配、block 执行顺序与臂顺序由配置中的固定
随机化规则产生，并在看见正式分数前冻结。6 个 JEPA stacks 全部运行；不能只保留高分 stack
或只重跑失败方向。

三个 Reader seeds 各与两个 JEPA order stacks 配对。Delayed 面板因此只产生配置登记的
unique pre/post Reader calls；同一 Reader receipt 在其两个 order stacks 及 Qwen/blocked 两臂
间复用，不能通过重复调用扩大分母。正式 decision rows 的完整 Cartesian 分母由
`population.root_count × mappings × arms × jepa_stacks` 推导并逐 key 核对。

所有登记行都进入固定分母。Reader 解析失败、拒绝、超时、`UNKNOWN`、JEPA 非有限输出、
无合法动作或运行后缺失的模型输出，都按配置中的预注册 fallback/penalty 计分；基础设施导致
整个登记 key 缺失则属于执行合同错误，不能静默缩小分母。

服务器可以按 batch、job array 或断点恢复执行，因此 JSONL 的物理行顺序不是科学条件；完整
key 集合、每个 block 的 frozen arm position、共享 acquisition 和 checkpoint binding 必须逐项
匹配登记 schedule。执行结束还需提供严格小型 execution audit：scientific deviation 与
unresolved infrastructure incident 必须为零；已修复且没有改变科学语义的 infrastructure
incident 可以非零并进入 capsule 计数。

Reader query 与 JEPA decision 各自使用 runtime 中持久绝对 `execution_state_root` 下的
append-only journal；移动或复制 runtime 文件不得改变该状态根。验证和恢复均按稳定
query/decision key 对齐，而非依赖物理行顺序或当次执行顺序。Scorer 必须逐 leaf 核对 journal
与 raw rows/receipts。已 finalized 的 key 只能原样复用首次结果；尚未 claim 的 key 才能执行。
若 claim 已持久化而 final 缺失，无法证明后续调用仍是首次结果，必须作为 unresolved
infrastructure incident 停止，不得静默重采样。

该机制用于防止诚实执行中的崩溃、恢复和 job-array 误重采样，不是对恶意服务器的远程证明。
有意删除/篡改 journal 或更换 `execution_state_root` 属 scientific deviation，会使本协议失效。

本协议没有基于性能的提前停止。Bridge 很差、exact headroom 为零、Reader 大量
`UNKNOWN` 或中间均值为负，都必须完成正式 delayed roster 并由 scorer 给出对应结果状态。

## 6. 指标与统计分析

`analysis.primary_metric` 固定为
`post_feedback_penalized_primitive_action_cost`。对每个登记 cell，learned JEPA 只选一次
primitive first action；随后由 evaluator-private deterministic exact scorer 计算该真实
successor 的 `1 + private-oracle shortest remaining length`。这不是递归 JEPA rollout。无
action、非有限或其他模型输出失败使用配置固定的
`3 × registered decision-state private-oracle shortest remaining length` penalty，并保留在分母。
该 oracle 只在 evaluator 内用于固定预算和评分，绝不进入 Reader 或 JEPA 输入。

唯一 primary estimand 是 delayed 面板在 post-feedback 时点的：

```text
reader_output_blocked_blind_jepa 的 penalized primitive action cost
− qwen_online_verified_jepa 的 penalized primitive action cost
```

其机器字段为
`reader_output_blocked_blind_jepa_minus_qwen_online_verified_jepa`。

正值表示 verified Reader 降低了后续动作代价。动作代价、无效输出 penalty、聚合顺序和
bootstrap 参数由 `config/experiment.json` 定义；不得在看到结果后改为 accuracy、筛掉失败
或选择有利 cell。

正式区间使用 root-first stratified paired bootstrap：先在每个 root 内按登记顺序平均同
Reader lineage 的两个 order stacks，再平均两种 mappings 和三个 Reader lineages 并形成
配对差；之后按 history template 分层重采样 roots。统计 n 始终是 canonical root，不是模型
调用数。除总体 CI 外，还报告 6 个 JEPA stacks 的方向和分布，用于判断组件桥接是否稳定，
但不能把 stacks 当作增加环境样本量的替代品。

正式 scorer 会重新加载冻结 V-JEPA、P0/V2 和六个 stacks，对所有 JEPA decision rows 做
独立模型重放。action、route、rule token、model status、真实 cost 和输入防火墙必须完全一致。
不同合法 CUDA kernel 可能产生有限末位差，因此 action score 最大差、bitwise 相同行数与
predicted-successor hash 匹配数只作为诊断，不设容差门，也不因这些字段单独判 invalid；一旦
它们导致 action 或其他科学字段改变，仍会精确判 invalid。V-JEPA latent 必须先按 Stage 4B
登记的 float16 cache interface round-trip，再以 float32 输入下游模型。

强制辅助量包括：

- blocked 与 exact 的同定义 cost 差，用于量化当前 JEPA 接口上的可达 headroom；
- oracle 与 exact 在 post-feedback 的一致性；
- pre/post Reader outcome、verified belief 转移和 conditioned/blind 路由计数；
- 解析、校验、timeout、非有限动作和 penalty 计数；
- 6-cell Bridge 的逐类 aggregate census。

这些诊断用于定位“Reader 没恢复”“恢复但 JEPA 没利用”“个别 stack 不稳定”等原因，不能
取代 primary estimand。

## 7. 有效性与结果解释

以下情况使执行合同无效：fresh-root 隔离被破坏；任何私有 mapping/gold/future 信息泄漏给
Qwen 或正式 planner；四臂未共享同一 acquisition；Qwen belief 被确定性 oracle 代码更新；
未知状态没有使用 paired blind；checkpoint lineage 不匹配；完整 roster 缺失或重复；评分器
与登记 cost/penalty/聚合不一致；发生未登记的科学协议变化。

以下情况是有效的模型结果，不是无效：Reader 不 abstain、post-feedback 仍错误或
`UNKNOWN`；exact 与 blind 没有 action headroom；Qwen 不优于 blind；部分或全部 stacks
方向为负；模型输出失败但已按规则留在分母。Scorer 必须按配置固定优先级生成且只能生成
以下状态之一：

- `INVALID_EXECUTION_CONTRACT`；
- `INDETERMINATE_NO_STRUCTURAL_HEADROOM`；
- `JEPA_CONTEXT_BRIDGE_FAILED`；
- `VALID_NO_READER_GAIN`；
- `VALID_INCONCLUSIVE`；
- `UNSTABLE_READER_JEPA_BRIDGE`；
- `QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE`。

这些状态是完整执行后的解释，不是性能提前停止条件。

只有完成全部 rows 后，delayed 主对比与 exact headroom 的登记 CI 下界均大于零、6 个 stack
的主对比方向全部为正且所有合同检查通过时，才能声称：在本协议的 closed two-rule
SwitchDoor 中，冻结 Qwen Reader 从登记 diagnostic acquisition 得到的反馈后 verified rule，
在同 mapping、独立 fresh L3 counterfactual cells 上改善了冻结 Stage 4B JEPA 的一步动作决策。

即使完整合格，也不得声称：LLM 从 raw RGB 自主发现规则；开放规则或概率 belief 已解决；
LLM/JEPA 学会选择信息性 probe；系统形成物理连续跨关轨迹；JEPA 支持递归 rollout；系统已
端到端联合训练；结论推广到其他环境、ARC-AGI-3 整体或一般世界模型。

## 8. 服务器数据边界

服务器内部保留 raw events、prompts、模型原始输出、Reader/decision execution receipts、
append-only journals、root/cell identity、RGB、latents、checkpoints、路径、日志和 bootstrap
draws。对外只转达由正式 scorer 生成的有限结果 capsule 及简短环境/偏差摘要。由于原始数据
不能回传，接收端只能说明“服务器内部完成了登记的绑定与评分检查”，不能声称本地独立重放。
