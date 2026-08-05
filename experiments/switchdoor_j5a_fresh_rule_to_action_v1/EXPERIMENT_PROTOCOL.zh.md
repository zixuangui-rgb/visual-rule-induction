# SwitchDoor J5A 实验协议：新鲜规则到行为验证

## 1. 研究问题与阶段定位

J5A 只回答一个主要问题：

> 在前序实验未使用的新 SwitchDoor roots 上，J4C 选定的结构化 evidence→rule 接口，相比同一冻结模型直接读取 RGB，能否获得更高的 root-macro full-rule gold-optimal operational success？

候选规则只进入固定规划器；环境状态转移始终使用该题的 gold hidden rule。否则错误规则会同时
支配规划器和模拟器，二者仍彼此一致，实验就无法暴露规则错误。

本阶段 inference-only：不训练 encoder、probe、LLM 或 planner。LLM 只输出两字段规则，任务状态
是精确符号状态，MOVE/INTERACT 计划由固定 BFS 产生。因此 J5A 是 fresh 泛化、接口接合和错误
传播验证，不是 learned planning、端到端视觉控制或独立于规则 exact 的新行为能力测试。

## 2. J4C 选路如何进入 J5A

事前规则是在两个非特权结构化候选中比较 `root_macro_full_rule_exact` 点估计：较高者进入 J5；
精确并列时选 predicted；没有最低分阈值。

用户提供的 J4C 结果为：

| 候选路径 | exact |
|---|---:|
| `structured_observed_support` | 227/256 = 0.88671875 |
| `structured_predicted_query` | 211/256 = 0.82421875 |

因此 J5A 选择 observed。J4C 的 predicted−observed 差为 −0.0625，95% CI
[-0.1328, 0.0040]；该区间跨 0，所以选择是遵守事前点估计规则，不是宣称 observed 对 predicted
有统计显著优势。J5A 结果不得反向改选。

仓库没有服务器原始 `report.json`，不能伪造其 hash。机器配置明确记录上述待核验计数和选路，
但 formal 状态要等 `freeze-j4c-selection` 从真实报告字节核验并绑定：协议、数据角色、labels 身份、
模型、完整生成配置、四路径、64 roots/256 samples、两项 exact 计数、逐类混淆矩阵及候选差异
区间。缺少真实回执时拒绝 formal 属于来源
有效性检查，不是性能门。

## 3. 冻结的 observed 前端

selected 路径只读取 observed support：

```text
H0/H1/H2 PNG
  -> frozen V-JEPA ViT-B/16 encoder
  -> 24x24 latent tokens
  -> CPU adaptive pool to 7x7
  -> float16 cache roundtrip
  -> three frozen state probes in float32
  -> three anonymous complete observer records
  -> frozen Qwen3.5-9B
  -> {switch_mapping, door_response}
```

encoder commit/checkpoint、三个 probe seed/hash、预处理和解码语义全部在
`config/experiment.json` 冻结；路径、device 和 cache 位置不冻结。三个体积很小且不能从公开
model ID 直接恢复的 probe head 以可验证 base64 交付件随包提供；服务器解码后必须通过
config 中的 SHA-256。大体积 V-JEPA source 与 encoder checkpoint 是外部工件，但仍必须通过冻结
source commit 和 checkpoint SHA-256。feature cache 使用由 encoder/checkpoint/preprocessing
身份派生的 namespace 和 `FEATURE_CONTRACT.json`，不允许静默复用其他前端留下的同形状特征。

Q0 像素不进入 observed 前端，只使用公开且 rule-neutral 的 Q0 PNG hash 重现 J4C 已冻结的
probe-record 排序。该排序在同一 root 的 C0–C3 间共享，不携带答案。

服务器正式运行前必须对 J4C 全部 256 个唯一公共样本执行 exact payload parity。它只读取
J4C 公共 RGB 和公开 observed payload，不读取 labels/scorer-only；用途是确认服务器实现的
selected 接口与产生 J4C 结果的接口完全相同。完整检查必须写出绑定前端身份、J4C
公开数据身份和 256/256 exact 结果的机器回执；它先核对 J4C 自带的
`data/source_receipt.json` 中的协议、计数以及 aligned/frames/labels 身份，但不打开 scorer-only
标签文件。confirmation evidence exporter 必须同时接收该回执和对应的 J4C 公共数据包，并现场
重算当前 source receipt 与 `aligned_samples.jsonl` 的 SHA-256。development
允许不带回执和 J4C 数据包联调，带 `--limit` 的 parity 也只能作为 smoke。这些是来源/接口有效性
条件，不依赖模型得分，不是性能门。回执用于可复核地绑定来源，不被视为抵御恶意篡改的密码学证明。

## 4. 数据设计与独立单位

精确数量和种子以机器配置为准：development 8 roots，confirmation 64 roots；每个 root 包含
C0–C3 四条规则。统计独立单位是 `root_id`，不是 sample、request、task 或 rollout。
confirmation 的 64 roots 与 J4C 的独立单位规模一致，目的是在等规模 fresh 数据上复核接口效应，
而不是在看过 J5 结果后扩样追求显著性；最终不确定性由配对 root bootstrap 如实给出。

每个 root 有三个不同布局：

- `support_evidence`：产生 H0/H1/H2 和 rule-neutral Q0；
- `mapping_rollout`：只检验 switch mapping；
- `response_rollout`：只检验 door response。

同一 root 的四条规则共享几何根结构并形成配对重复测量。每个 rule sample 的模型规则只生成
一次，随后原样复用于两个任务。任务目标、gold rule、rollout state、私有最短计划、root/path
身份和 scorer metadata 均不得进入模型输入。

新鲜性与可解性审计包括：

- 与登记过的前序数据、development/confirmation 之间不存在 D4 对称加全局红蓝交换后的布局
  语义轨道重叠；
- PNG 不与前序资产或另一 split 精确重复；
- 公开行按 opaque sample ID 排序，不保留 C0–C3 生成顺序；
- support 符号轨迹在 C0–C3 下唯一确定规则；
- 图片与状态一致，交互 switch 和两扇门状态可见；
- 每个 root 的四规则和两个任务完整；
- oracle 可解，注册的单字段 flip 具有预期判别效果。

## 5. 两个互补任务

### 5.1 Mapping-critical

初始两扇门关闭。到空间目标的唯一通路经过一扇 target door，同时两种 switch 在开门前均可达。
gold 最短计划必须包含 MOVE 和 INTERACT。gold 计划至多打开 target door 一次，因此
`open_only/toggle` 在本任务中中性；只翻转 mapping 后，一次提交的计划必须在真实 gold 环境中
失去成功。

### 5.2 Response-critical

初始两扇门关闭。公开目标要求两种颜色的 switch 各交互至少两次、最终两门均打开、再到达空间
目标。两种 switch 被对称操作，因此 mapping 只交换门身份而不改变目标；`open_only/toggle`
决定重复交互的实际后果。

为避免错误规则靠冗余动作碰巧完成，gold-optimal success 同时要求公开目标达成且动作数等于真实
gold rule 下的私有最短长度。只翻转 response 必须破坏该成功，翻转 mapping 应保持任务中性。

两项任务共同检验完整规则。按构造，主执行中的 full-rule gold-optimal success 与完整规则
exact 必须逐样本相等；scorer 会现场检查这一不变量。

## 6. 条件与唯一变化项

每个 root×rule 评估：

1. `selected_structured_rule`：observed evidence 经冻结模型得到的规则；
2. `direct_rgb_rule`：同一模型从 H0/H1/H2/Q0 RGB 得到的规则；
3. `gold_rule_oracle`：执行器和任务上限；
4. `gold_single_factor_flipped`：每项任务各翻转其目标字段，验证判别力；
5. `constant_rule_c0_baseline`：恒猜 C0，平衡四规则下完整 exact 严格为 25%。

selected/direct 固定相同的模型 revision、权重状态、thinking、采样配置、seed 方法、单次 completion、
输出 JSON 合同和生成上限。两条路径只保留 J4C 注册的 evidence 内容和 path-specific task text
差异。direct 需要四张 RGB，observed 需要三条结构化记录；原生信息预算不同，因此 J5A 比较的是
完整接口效用，不是 raw JEPA latent 对 RGB 的 encoder-only 因果效应。

## 7. 规划与真实执行

固定 BFS 接收精确任务状态、公开目标和候选规则。

- 主执行 `commit_once_then_execute_in_true_environment`：开始前一次性提交完整计划，观察真实后果
  后不得修改；
- 辅助执行 `replan_each_step_with_frozen_rule`：每步读取精确当前状态，但始终使用同一候选规则；
  它只诊断错误规则能否靠反馈恢复，不替代主结果。

两种模式的环境都按 gold hidden rule 转移。replan 仍不是视觉闭环，因为 current state 是精确
符号状态。

## 8. 指标与统计

唯一主指标：

```text
root_macro_full_rule_gold_optimal_operational_success
```

每个 sample 只有 mapping 和 response 都 gold-optimal 成功才记 1；先在一个 root 内平均 C0–C3，
再跨 64 roots 求均值。唯一主比较是
`selected_structured_rule - direct_rgb_rule`。95% CI 使用以 root 为 cluster 的 2000 次 bootstrap。

诊断项包括任务分项成功、full/mapping/response exact、parse/truncation、
`P(nontruncated ∧ parse-fail)`、`exact_given_parsed`、互斥无效原因计数、预测分布、目标成功、
action regret、无计划、执行协议错误、response 类型分层和 replan 恢复。空白、非法、截断或缺失
模型产物在固定分母内计错；基础设施失败要补齐原 request 后统一评分。

没有性能硬门。selected 不优于 direct、低于恒猜、恒定输出或 CI 跨零都属于有效且需要完整报告
的实验结果。

## 9. 什么会使实验无效

以下情况应停止并修复：

- 数据泄漏、跨 split/前序轨道重叠、图片/状态错位或 support 不可唯一解；
- J4C report、selected 前端、模型 revision 或生成配置错绑；
- confirmation 被用于 prompt、checkpoint、选路或模型选择；
- J4C public parity 不是完整 256/256 exact、回执身份不匹配、当前 J4C 公共
  `aligned_samples.jsonl` 与回执不一致，或 confirmation evidence 没有在导出时完成这些核验；
- task 不可解、oracle 不全成功或单字段 flip 没有注册判别力；
- 环境错误地按候选规则而非 gold rule 转移，或 committed 计划执行后被改写；
- 模型看到标签、任务目标、私有状态、身份字段、其他路径 payload 或 scorer metadata；
- selected/direct 除注册的证据接口外还改变了模型状态、输出合同、预算或请求策略；
- 按答案内容 retry、语义修复、回退 gold，或把无效/缺失输出移出分母；
- 把 request/task 当作独立样本而不按 root 配对统计。

依赖版本、GPU 数量与拓扑、并行、batch、sharding、容器、绝对路径、cache 和 scheduler 可以由
服务器 Agent 适配并记录；这些环境差异本身不使实验无效。

## 10. 允许的结论边界

J5A 最强只能支持：在固定 SwitchDoor DSL、精确下游状态和固定 planner 下，observed 或 direct
完整 evidence→rule 接口在 fresh roots 上产生了更可靠、相当或更差的规则产物，并且这些产物能
否无人工修复地接入执行器，使字段错误投影为预期的真实环境后果。

J5A 不能单独证明 raw JEPA latent 优于 RGB、LLM 学会规划、视觉闭环成立、长程世界模型成立、
未知 DSL/程序综合成立、EM/联合训练有效，或 ARC-AGI-3 已解决。
