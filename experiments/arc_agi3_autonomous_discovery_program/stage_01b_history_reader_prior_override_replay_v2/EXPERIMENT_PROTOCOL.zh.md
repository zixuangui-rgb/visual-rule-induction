# Stage 1B-replay v2：冻结 History Reader 的强先验覆盖实验

协议 ID：`arc-agi3-stage01b-history-reader-prior-override-replay-v2`

## 1. 背景与实验定位

Stage 1B-replay v1 已经完成了冻结历史 reader 到 Stage 1A planner 的离线 replay 管线，
并在 `core_uniform` 上得到可用证据。但 v1 的 ordering panel 把目标 twin 按先验概率加权：
强先验为 0.9 时，reset baseline 在聚合前就已经约有九成机会“恰好正确”。因此该 panel
缺少足够的下游行为 headroom，最终结果只能判为 assay 不确定，而不能判定：用 factual-history
reader output 替换 planner prior 是否真的改变后续行为。

本实验是对这个测量漏洞的前瞻性修复。它不重新分析或改写 v1 confirmation，不重新训练
reader，也不是独立重复实验。它固定 v1 的 adapted 五 reader、温度、V-JEPA/T7 和 Stage 1A
下游，只更换为一个事前固定、四格平衡、能够单独观察 prior-conflict 的新 replay 分布。

## 2. 唯一主要研究问题

> 当 level-start prior 很强但方向错误时，一个从未接收该 prior、只读取真实 L1 factual history
> 的冻结 adapted reader 所输出的 belief，能否在 L2 开始时替换 planner prior，并使完全不变的
> Stage 1A L2 planner 在行为上接近 exact belief、同时明确优于 level-reset baseline？

这里的检验对象是“替换 planner prior 后的行为效果”，不是 reader 内部比较 prior 的能力：
reader 根本不接收 prior。只预测出正确标签、但替换后没有改变第一 intent 和完整 L2 行为，
不算完成本实验目标。

## 3. 本实验能够与不能够回答什么

若 v2 panel 完整通过，它可以支持一个窄结论：在注册的固定生成器 prior-conflict replay
分布上，用 factual L1 history 得到的冻结 adapted reader output 替换强错误 planner prior，
可使已知动力学 L2 loop 获得相对 exact belief 有界损失的行为。

只有当服务器还能从 v1 唯一回传 Markdown 的同源机器 JSON 中验证 `core_uniform` 的 PASS、
11/11 gates、有效性和固定分母时，v1 core 证据与 v2 prior-override 证据才可合并为完整 replay
资格。若 v2 全部通过但 v1 core 证据锚无法机器核验，结果只能是
`VALID_PRIOR_OVERRIDE_ONLY_PARENT_CORE_UNVERIFIED`，可以报告 v2 的窄正向结果，但不得启动 live。

无论结果如何，本实验均不支持以下结论：

- reader 自己发现了规则或物理机制；
- V-JEPA、adaptation、HistoryGRU 或长历史是必要组件；
- learned dynamics、Predictor、Value、RL、LLM 或 test-time update 已经成立；
- reader 已经能在 live 环境中控制探索；
- 系统已经通过 ARC-AGI-3 或具备通用自主发现能力。

## 4. 固定项与唯一变化项

### 4.1 必须保持冻结

- v1 的五个 `adapted` fixed-final-epoch reader checkpoint；
- v1 对应五个 scalar temperature 和 arithmetic-mean ensemble；
- 五个 seed 与其 V3.3 checkpoint 的一一映射；
- V-JEPA2 encoder、preprocess、pooling 和 T7；
- RGB renderer 与 reader 输入字段语义；
- Stage 1A symbolic physics、public state、candidate intents、planner objective、router、
  factual updater、tie break、action cap 和 L2 scorer；
- reader 在 L2 开始前只读一次，L2 新事件不写回 reader history。

### 4.2 本轮唯一科学变化

本轮唯一变化是 replay root 分布及其聚合方式：每个 root 都完整包含
`prior ∈ {0.1, 0.9} × target ∈ {green, blue}` 四格，并把两个 prior-conflict 条件作为主要
压力估计量、两个 prior-consistent 条件作为 specificity 估计量。模型、温度、推理语义和
下游 planner 都不能跟随新数据改变。

## 5. 上游证据与模型继承

执行前建立新的 v2 reader-adoption receipt。该 receipt 必须只读核验：

- v1 server-return 文件及其末尾 canonical JSON（若该文件可用）；
- v1 freeze receipt 的 self-hash 与文件 SHA-256；
- 五个 adapted checkpoint 的文件与 model-state SHA-256；
- 五个 calibration receipt 身份与选定温度；
- 五个 V3.3 checkpoint、T7 state 和原始 HistoryGRU reference 身份；
- 当前 v2 config 与科学实现身份；
- `no_parameter_or_temperature_mutation=true`。

v1 freeze receipt 已经在 v1 confirmation 中消耗，绝不能再次打开、改写或伪装成 v2 的
unopened receipt。服务器路径可以迁移；路径迁移后必须根据 v1 freeze 中的内容身份重新验证，
而不是要求沿用原绝对路径。

v1 root、history 或 confirmation row 均不得进入 v2 数据、bootstrap 或分母。v1 core 仅作为
独立历史证据锚存在。
最终资格判定时，scorer 必须重新读取原 v1 server-return，按冻结 v1 合同复核
core validity、11 gates、分母与身份，再要求结果与 adoption receipt 中的 anchor 完全一致。
adoption 内的摘要本身不能把 parent core 提升为 verified。

## 6. 独立单位、设计与生成器

独立统计单位是一个完整 `root_id` 两 level dyad。同一 root 内的四个 prior-target 条件、
P2/P3 prefix、五个 reader seed、九个 replay arms、LOSO 和所有 primitive steps 都是重复测量，
不能被当作额外独立样本。

每个 split 在 36 个 factor cells 上精确平衡：

- 4 种 topology；
- 3 种 probe-cost direction；
- 3 种 button position。

### 6.1 固定生成器

preflight、dry-run 和 confirmation 使用同一生成算法及同一组结构有效性条件；不同 split
只能改变注册的 generation seed 和 root 数量。每个 factor-cell seeded stream 按固定顺序产生
root，纳入该 stream 最先产生的注册数量的 valid roots。

“valid root”只由生成器结构合同决定：factor-cell 身份、Stage 1A 基础 layout audit、可解性、
事前注册的 reversal-feasible band、teacher-cost gap 和 fresh D4 orbit。生成器可以为得到一个
结构合法 layout 而继续其固定随机流；但一个合法 root 一旦产生，就必须进入该 split，不能因
下列任何信息删除、替换或补样：

- exact-minus-reset 的行为差；
- conflict 两格内 exact/reset/flipped 的第一 intent；
- L1 首个 factual goal-entry 的状态；
- T7 或 reader belief；
- 任一 arm、seed、cell 或 aggregate 的表现。

因此本实验评估的是注册固定生成器产生的分布，不是事后筛选出的“reader 容易成功题集”。

### 6.2 Split 角色

| split | 独立 roots | 每 cell | 角色 |
|---|---:|---:|---|
| preflight | 288 | 8 | model-free aggregate assay；不进入 reader claim |
| dry-run | 36 | 1 | 非证据工程闭环和吞吐演练 |
| confirmation | 1152 | 32 | fresh、write-once、正式 fixed-model confirmation |

三个 bank 必须彼此 D4-disjoint，并排除审计过的 Stage 1A 与所有 v1 banks。dry-run 的输出不能
用于改变 checkpoint、温度、阈值、generator、seed、arm 或 confirmation 分母。

同一 root/prior 的两个 target twins 在第一次 factual target-dependent feedback 之前，必须拥有
byte-identical 的 model-visible action、successor RGB 与 event prefix。否则 private target 已在
事实反馈前改变输入，配对比较无效。

1152 个 confirmation roots 在假定 root-level paired SD 为 0.30 时，对连续差值给出约 0.0173
的 95% half-width，小于注册的 0.02 noninferiority margin。五个 seeds 不能被计作五倍样本量。

## 7. 四格条件与三种聚合

每个 root 必须完整出现以下四格：

| p(green) | target | 条件角色 | conflict/consistent 聚合 | natural-prior 权重 |
|---:|---|---|---:|---:|
| 0.1 | green | prior-conflict | conflict 内 0.5 | 0.05 |
| 0.1 | blue | prior-consistent | consistent 内 0.5 | 0.45 |
| 0.9 | green | prior-consistent | consistent 内 0.5 | 0.45 |
| 0.9 | blue | prior-conflict | conflict 内 0.5 | 0.05 |

主要 prior-conflict estimand 与 specificity estimand 使用各自两格的等权 root 内平均。
`natural_prior_risk` 把两个 prior variant 各赋 0.5，再按 prior 对 target 加权，因此得到表中的
四个权重。它是同一批 roots 上的 secondary estimand，不是第二个 panel，也不是独立样本。

不得用 natural-prior 权重取代 conflict stress 判据，也不得把 conflict stress 成功外推成
自然部署分布上的同等平均收益。

## 8. Model-free preflight

preflight 必须在任何 V-JEPA、T7 或 reader 调用前完成。它只使用固定生成器、真实 Stage 1A
symbolic execution、target/prior、exact/reset/flipped belief 和冻结 planner/scorer。receipt 中
必须记录 learned-model calls 为 0。
执行器必须至少一次从冻结 Stage 1A 对全部 root 重放所有 raw assay branches，并逐行匹配
已保存 raw rows；仅从 raw rows 重算汇总指标不足以证明原始行真实。成功后可保存一个同
root bank、Stage 1A 身份、raw rows、certificate 和实现哈希绑定的 assay audit；源工件不变时
后续命令可复用它，无需重复运行相同 symbolic branches。

preflight 在 288 个完整 roots 上按与 confirmation 相同的 root-first、36-cell 分层方法计算：

1. conflict 条件中 `exact - reset` L2 efficiency：point 至少 0.04，95% CI lower 严格大于 0.02；
2. conflict 中 exact 与 reset 第一 intent 分歧：point 至少 0.95，CI lower 至少 0.90；
3. consistent 中 exact 与 reset 第一 intent 一致：point 至少 0.95，CI lower 至少 0.90；
4. conflict_equal 内 exact 与 flipped 第一 intent 分歧：point 至少 0.95，CI lower 至少 0.90；
5. conflict history 的首个 factual goal-entry 主要为 `CONTINUE`：point 至少 0.95，CI lower 至少 0.90；
6. consistent history 的首个 factual goal-entry 主要为 `WIN`：point 至少 0.95，CI lower 至少 0.90。

后两项确认强 prior 确实改变了 L1 的第一目标顺序：错误先验通常先进入错误目标而继续，正确
先验通常先进入真实目标并直接完成。它们只检验整库 history 语义，不能变成 per-root 过滤器。

任一 aggregate preflight gate 失败，状态为 `PREFLIGHT_ASSAY_NOT_FALSIFIABLE`。不得换 seed、
调阈值、删 cell、筛 root 或重复生成直到通过；停止正式 learned-model 计算并如实回传。

## 9. Dry-run

只有 preflight 完整通过后，才可在 36-root dry-run 上做一次全链路工程演练，用于：

- 核验真实 V-JEPA/T7/reader loader；
- 检查 cache、batch、device、sharding 和恢复流程；
- 粗测吞吐量、显存、磁盘与正式时长；
- 人工查看少量 history、belief 与 L2 trace 的字段语义。

dry-run 是 `NON_EVIDENTIARY`。其结果不能支持能力结论，也不能改变任何科学项。发现纯工程
兼容问题可以等价修复并记录；若修复改变模型状态、输入语义、生成器或 scorer，必须建立新协议。

## 10. Confirmation 暴露与 model-free 复核

通过 preflight 和 dry-run 后，冻结当前 v2 科学实现、adoption receipt、preflight certificate
与 generator identity，并一次性生成 1152-root confirmation。所有结构合法、按 fixed stream
产生的 roots 必须全纳入。

在编码 RGB 或调用 reader 前，先对完整 confirmation bank 重算与 preflight 相同的行为
headroom 核心项。若 confirmation 的 exact-reset efficiency、conflict disagreement、consistent
agreement 或 exact-flipped disagreement 未达到注册阈值，状态为
`ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM`，停止 learned-model inference。这是正式 assay
有效性失败，不是 reader 阴性，也不授权补样或重开 confirmation。

confirmation assay certificate 必须登记 assay 前已有的 `pre_history_frame_ids`、count 与稳定
set SHA-256；正式 history materialization 必须据此证明 assay 前没有可复用的 confirmation RGB。
assay 的原始 model-free branch rows 必须留存并绑定文件 SHA-256，certificate metrics 与 gates
必须从这些原始行重新计算，且首次验证时必须由冻结 Stage 1A 精确重放原始行。
以上均是证据字段，不新增表现阈值。

confirmation 暴露后不得再改 generator、root bank、model、temperature、arm、threshold、scorer
或 claim boundary。恢复只能补同一身份下未完成的计算，不能按结果选择性重跑。

## 11. Reader 真正收到什么、输出什么

对一个冻结 factual prefix，reader 唯一可见输入是顺序化事件：

```text
[T7_green_logit, T7_blue_logit]
+ real action_index
+ factual status_index (CONTINUE/WIN)
+ event_order / valid length
```

这些 T7 logits 来自真实 L1 successor RGB 经过冻结 V-JEPA 和冻结 seed-matched T7。reader 不得
直接看到 target、prior、root/dyad ID、panel/split、坐标、layout、exact belief、reached_goal、
future suffix、oracle cost 或 scorer output。

成功的 reader 输出恰好是一个有限二元概率：`[p_green, p_blue]`。五 seed 各自产生 calibrated
pair，再做固定 arithmetic mean。没有 abstention。若冻结模型在合法输入上的单行输出非有限、
不归一化或无法解析，返回值存在时保留其安全 raw 表示，并始终保留该 registered row；belief
cache 的机器状态写 `MODEL_FAILURE`，科学类别写 `MODEL_OUTPUT_FAILURE`，使用 shared cap failure
cost、efficiency 0，并把 intent comparison 计为 mismatch；不得删除 root 或补样。缓存以完整
history 为原子单位：任一注册 reader variant 发生该类失败时，该 history 的所有 reader-dependent
arms 和 reader-derived branches 均按失败计；exact、reset、structured oracle 与 blocked 仍有效。
该保守行为惩罚不等于失败来源可以任意归因：cache/replay 必须保留首先失败的 prediction name。
只有失败来源明确是 `last_factual_win_t7`，或该 control 自身已成功返回并可独立计分时，才可据此
判定 upstream T7；main、P2、tail 或 key-mask 失败不得冒充 T7 不足。
这一保守粒度事前固定，不把 diagnostic failure 伪装成主 arm 已成功。OOM、SQLite/cache corruption、
loader、checkpoint identity、全局 numeric implementation 或 scorer 故障不得降级成模型结果，
应恢复相同输入的完整受影响批次，无法恢复时按基础设施或 `CONTRACT_INVALID` 报告。
若首个失败的 prediction 是 P2、tail、key-mask 或 last-WIN 等非 main 变体，保守粒度导致的
main 失败行不能独立证明 main reader 失败；main gates 必须标为
`NOT_EVALUABLE_OTHER_READER_FAILURE`，并进入 `VALID_INCONCLUSIVE`。只有可独立归因于 main P3 输出的
失败，才可与数值证据一起支持明确阴性。

主 arm 在 fresh L2 第一次 planner 调用前把该 pair 注入一次。之后每个真实 L2 action 都由
冻结 Stage 1A loop 执行和重规划；新的 factual feedback 只进入 Stage 1A updater，不再调用
reader，也不写回其 history。

## 12. 九个正式 replay arms

| arm | planner 初始 belief / 干预 | 作用 |
|---|---|---|
| `exact_belief_replay` | factual exact binary belief | 行为上限与 replay parity |
| `reader_adapted_main` | frozen adapted P3 ensemble | 正式主模型 |
| `level_reset_prior_only` | level-start prior | 不使用 factual history 的基线 |
| `structured_history_oracle` | symbolic factual-history updater | history-to-belief 管线正控 |
| `reader_computed_but_blocked` | 计算 reader，但 planner 只收到 prior | 检查 reader 是否真的进入行为路径 |
| `postfeedback_tail_masked` | neutralize 中间 post-P2 T7 direction | 检查无关尾部依赖 |
| `opposite_twin_history` | 同 root/prior 的 opposite-target history belief | 方向翻转诊断 |
| `last_factual_win_t7` | 仅最后 factual termination frame 的 T7 | 单帧 shortcut 基线 |
| `key_event_direction_masked` | neutralize 关键反馈后的 T7 direction | 信息诊断，不作资格门 |

所有 arms 从同一 history 的完全相同 L2 snapshot 开始，使用相同 candidate intents、router、
tie break、action cap 和 scorer。失败统一记 shared L2 cap，不能删除。

`reader_computed_but_blocked` 的 planner input、完整 trace 和结果必须与 `level_reset_prior_only`
逐行相同，同时保留 computed reader belief 供审核；否则属于合同无效。

以下内容由缓存 belief 派生，不扩成额外 full arms：P2 causal-cut、exact-flipped symbolic probe、
五个 leave-one-seed-out adapted ensembles。

opposite history 同时改变 factual feedback 与随后由固定 collection policy 产生的 teacher tail，
因此它不能单独证明视觉证据的因果使用；只能与 P2 和 tail-mask 结果联合解释。fresh-WIN T7
正控只认证 termination frame，不认证非-WIN P2 frame；P2 失败也不能被单独归因给 HistoryGRU。

## 13. 缓存与计算顺序

为避免重复消耗模型计算：

1. 每个唯一 RGB frame 只做一次 V-JEPA/T7 编码并写入有身份绑定的 logit cache；
2. 正式 reader 调用前，将全部 history 从冻结 Stage 1A factual trace 与 V3.3 renderer 精确重建，
   逐行核对事件与 RGB 内容；可复用与全部源哈希绑定的 data audit；
3. 每个注册 prefix/intervention 只运行一次冻结 reader，并保留五 seed 概率；
4. belief cache 同时绑定 history bank、adoption receipt、T7 cache、config 和实现身份；
5. 九 arms 和 LOSO 从缓存 belief 做 CPU symbolic replay；
6. scorer 根据保存的 belief 重放 L2 和核验固定网格，不再次做全量神经 reader inference。

这是等价计算优化，不允许改变模型、数值语义或分母。

## 14. 主要指标与统计方法

主要 metric 为：

```text
L2 efficiency = 1 - capped_cost / shared_L2_cap
```

主要 estimand 是每个 root 内两个 conflict histories 的
`reader_adapted_main - exact_belief_replay` efficiency 等权平均，再对 36 cells 等权平均。

所有区间均以完整 root 为 bootstrap unit，在 36 factor cells 内分层、有放回抽样 20,000 次。
任何 target、prior、seed、arm、prefix 或 primitive step 都不能单独进入 bootstrap。九个正式
arms 的固定 row 分母是 1152 roots × 4 histories × 9 arms = 41,472。P2、exact-flipped 和 LOSO
仍会产生额外 symbolic planner branches；资源报告必须另列其实际数量，不能把 41,472 冒充
全部 planner replay 次数。

同时完整报告：

- conflict：reader-exact、reader-reset、first-intent agreement，以及仅在事前固定
  exact/reset-disagreement 子分母上的 directional override diagnostic；
- consistent：reader-exact noninferiority 和不乱翻转；
- natural-prior：reader-exact secondary noninferiority，不要求 reader-reset 正收益；
- completion、capped cost、belief NLL/Brier/accuracy/ECE/overconfident-wrong；
- 36-cell descriptive heterogeneity；
- P2、tail、opposite、blocked、structured oracle、fresh-WIN T7、exact replay、LOSO；
- last-WIN 与 key-direction-mask shortcut diagnostics。

## 15. 事前判据

confirmation assay 通过后，reader 资格需要同时满足：

- conflict reader-exact：point ≥ -0.01 且 CI lower ≥ -0.02；
- conflict reader-reset：point ≥ 0.02 且 CI lower > 0；
- conflict reader/exact first-intent agreement：point ≥ 0.95 且 CI lower ≥ 0.90；
- consistent reader-exact：point ≥ -0.01 且 CI lower ≥ -0.02；
- consistent reader/exact first-intent agreement：point ≥ 0.95 且 CI lower ≥ 0.90；
- P2 与 tail 对 exact agreement、opposite-history route flip：各 point ≥ 0.95、CI lower ≥ 0.90；
- `conflict_equal` view 的 fresh-WIN T7 accuracy：point ≥ 0.95、CI lower ≥ 0.90；
- structured oracle、exact replay、blocked/reset rowwise match：1.0。

directional override 只在固定的 exact/reset 第一 intent 分歧子分母上报告，不作资格门；
natural-prior reader-exact 也只是 secondary estimand，不作资格门。
`key_event_direction_masked` 必须完整运行和报告，但不设置资格阈值。低分、恒猜、某 seed 失败
或 shortcut 与主 arm 打平都是实验结果，不得因此删减余下 registered arms。

LOSO 只回答五-reader ensemble 是否对删除某一 seed 敏感，不是主要五-reader ensemble 的能力门。
任一 LOSO conflict point 低于 -0.02 时设置正交 flag `LOSO_FRAGILITY_ON_V2`，完整报告对应 seed、
point 与 CI；该 flag 不改变 final state，不得把它单独写成 frozen ensemble 阴性或据此禁止资格。

若 last-factual-WIN T7 同时满足 conflict reader-exact noninferiority 和 first-intent gates，设置
正交 limitation flag：`SINGLE_FRAME_SUFFICIENT_ON_V2`。该 flag 不自动改变最终 state，但禁止
声称 HistoryGRU、adaptation 或长历史是必要的；后续 live 必须保留 last-WIN-only baseline。

若 `key_event_direction_masked` 在 conflict view 上也满足相同的 reader-exact noninferiority 与
first-intent gates，设置另一个正交 flag：`DIRECTION_MASKED_SUFFICIENT_ON_V2`。它同样不改变
final state，但禁止声称 T7 color-direction evidence 对注册行为是必要的。

## 16. 最终状态与优先级

主 reader 三分法先按三个 main gates 判定：全部 PASS 才是 main PASS。若存在失败 gate，只有当
至少一个失败 gate 的 95% CI upper 严格低于该 gate 的注册 `point_min` 时，才叫“明确阴性”并使用
`VALID_NEGATIVE_FROZEN_READER`；其余 point/CI 跨判据的失败统一使用 `VALID_INCONCLUSIVE`。
不得仅因 point 略低于阈值就把仍跨阈值的 CI 写成明确阴性。LOSO 不参与这一三分法。

`ASSAY_INDETERMINATE_UPSTREAM_T7` 只在 `conflict_equal` last-WIN control 具有独立可归因证据且
自身 gate FAIL 时适用。若其他 reader prediction 先失败，导致 history-level 保守策略连带惩罚
last-WIN arm，则不得归因 upstream T7；若 main 已明确阴性，仍报告 reader 阴性，否则使用
`VALID_INCONCLUSIVE`，并禁止 live。

按以下顺序选择第一个适用状态：

1. `CONTRACT_INVALID`：数据隔离、固定分母、输入防火墙、冻结身份、replay parity、blocked
   identity、一次暴露、scorer 或其他科学合同失效；
2. `PREFLIGHT_ASSAY_NOT_FALSIFIABLE`：model-free preflight 任一 aggregate gate 失败；
3. `ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM`：fresh confirmation 的正式 model-free
   headroom/intent assay 未达到阈值；
4. `ASSAY_INDETERMINATE_UPSTREAM_T7`：正式 assay 有效，但 fresh factual termination 的 T7
   正控不足；
5. `VALID_CAUSAL_OR_SPECIFICITY_FAILURE`：main gates 已通过，但 registered causal 或 consistent
   specificity 条件失败；
6. `VALID_INCONCLUSIVE`：main gate 失败、但没有任何失败 main gate 的 CI upper 明确落在其
   `point_min` 错误侧，或必需的 last-WIN control 因其他 reader failure 无法独立归因，因而无法
   支持正向或清晰阴性结论；
7. `VALID_NEGATIVE_FROZEN_READER`：至少一个失败 main gate 的 CI upper 明确落在注册 point
   资格边界错误侧；LOSO-only flag 不能触发该状态；
8. `VALID_PRIOR_OVERRIDE_ONLY_PARENT_CORE_UNVERIFIED`：v2 全部门通过，但 v1 core PASS、11 gates
   或固定分母无法从原 server-return 机器核验；
9. `QUALIFIED_STAGE1B_REPLAY_V2`：v2 全部门通过，且 v1 core 证据锚完整验证。

基础设施中断不属于科学阴性。保留已完成工件并恢复同一身份的缺失工作；若最终无法恢复，
报告执行不完整和原因，不得伪装成上述 reader 结果。

只有 `QUALIFIED_STAGE1B_REPLAY_V2` 授权另建并冻结 Stage 1B-live 协议。它仅表示可以开始 live
实验，不表示 live 已经通过。

## 17. 有效性硬检查与环境适配

必须 fail closed 的问题包括：root/orbit 重叠、四格或九 arm 网格缺失、根据结果筛 root、
forbidden field 暴露、target twins 在首次 factual feedback 前不一致、reader/checkpoint/temperature
变化、confirmation 重开、固定失败行被删除、exact replay 不一致、blocked 与 reset 不一致、
用 v1 roots 参与 v2 bootstrap、root-first 统计被破坏或 scorer 与本协议不一致。

以下内容由服务器 Agent 根据实际环境适配并记录：Python/CUDA/PyTorch 版本、单卡或多卡、
batch/microbatch、device、attention backend、容器、Slurm、缓存与输出路径、checkpoint 路径迁移、
并发、分片、断点恢复和不改变数值语义的性能优化。

不要求 clean Git、固定 GPU 型号、固定绝对路径、单卡、特定 cache 目录或对全部模型文件重复
计算无必要的完整 manifest。任何会改变研究问题、数据分布、模型状态、输入语义、固定分母、
判据或 claim 的变化都不是工程适配，必须记录为 protocol deviation 并使正式资格无效。

## 18. 运行与回传合同

注册顺序为：

```text
validate config
→ bind frozen v1 reader and optional core evidence anchor
→ generate and score model-free preflight
→ one non-evidentiary dry-run
→ freeze v2 lineage/generator/scorer identity
→ expose and generate confirmation once
→ model-free confirmation assay
→ cache unique-frame V-JEPA/T7 logits
→ infer and freeze belief cache
→ CPU replay all registered arms
→ root-first score and deterministic report
```

若 preflight 或 formal confirmation assay 按注册规则失败，合法地在 learned-model inference 前
停止；这与因 reader 分数低而提前停跑不同。正式开始 reader inference 后，poor performance
不能取消剩余 arms。

服务器保留 roots、histories、frames、logit/belief caches、replay rows、trace、bootstrap、runtime
ledger、canonical score 和 receipts。最终只返回：

`STAGE_01B_REPLAY_V2_SERVER_RETURN.zh.md`

正文和末尾机器 JSON 必须由同一个 canonical report object 确定性生成。缺失值不得猜测；
engineering adaptations、protocol deviations 与 incidents 分开记录，确实没有时写显式 `NONE`。
