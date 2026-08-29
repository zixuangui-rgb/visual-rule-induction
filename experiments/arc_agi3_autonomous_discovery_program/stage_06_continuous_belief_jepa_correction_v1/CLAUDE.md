# Stage 6 服务器 Agent 执行合同

## 任务

完整执行 Stage 6：在 64 个登记 fresh roots 上运行四臂、物理连续的三关 frozen Reader–JEPA loop，
完成服务器内部重放与评分，最终只转达有限 capsule。无论中间效果好坏都完成固定 roster。

运行前依次完整阅读：

1. 工作区 `EXPERIMENT_DESIGN_AND_HANDOFF_PRINCIPLES.zh.md`；
2. `EXPERIMENT_PROTOCOL.zh.md`；
3. `config/experiment.json`；
4. `README.zh.md`；
5. `RESULT_CAPSULE.zh.md`。

`config/experiment.json` 是机器科学事实的唯一来源。Runtime 只绑定真实服务器环境，不得覆盖科学配置。

## 不可自行改变的科学项

- 唯一问题：应用 verified Reader online update 是否相对阻断同一 update 降低完整 episode cost；
- 64 个登记 fresh canonical composite roots 是唯一独立单位；two mapping twins、Stage 5 事前指定的
  three primary-order frozen lineages 与 four arms 均嵌套在 root 内；
- 四臂及唯一区别：
  `online_multi_belief_jepa`、`reader_update_blocked_multi_belief_jepa`、
  `reactive_map_jepa`、`oracle_singleton_jepa`；
- 384 complete paired blocks 与 1536 full-episode trajectories 的固定分母；
- uniform/skew prior strata、登记 `prior_top_rule`、mapping twins sharing 与全部随机化；
- 每个 arm 使用独立同初态 engine clone，连续经过三关；factual ledger 与 belief 跨关保留；
- 每个真实动作后从新 RGB 重规划；每条非 oracle trajectory 只在 public verifier 判出的首次
  informative 真实 `INTERACT` 后调用一次 Reader，oracle 不调用；
- 完整 factual ledger 跨关保留；Reader-visible window 只含同关内以首次决定性事件结尾的最近至多 3 条
  真实事件，query/prompt/verifier/journal 绑定同一 bytes，不允许运行时截断、累积全历史或后续重问；
  该形状对齐 Stage 5 shortest bridge。正式模型调用前，三个实际冻结 adapter tokenizers 必须一致通过
  288-case 有界窗口 schema probe，每个 prompt 不超过 1024 tokens；
- Online 只有 accepted decisive Reader evidence 才更新；blocked 永不应用 update；reactive 禁止 exact
  bypass；oracle truth 不能进入其他 arms；
- Online/blocked 仅在首次决定性事件和 prompt bytes 相同时复用同一 raw Reader receipt；分叉后不能共享；
- 冻结 Stage 5 Reader/parser/verifier 与 Stage 4B P0/V2/V-JEPA；所有 optimizer updates 为零；
- 两候选分别预测、只聚合 scalar V2 scores；禁止 latent averaging、recursive latent rollout 或 prediction
  写入 factual belief；
- 登记 choice state 是 diagnostic probe 或闭集两规则 exact reference 首动作分歧；公开 geometry router
  只能执行可见 goal route 或两规则共享的第一动作，不能按 belief 做符号路由；
- `episode_penalized_primitive_action_cost`、blocked−online primary、root 内先平均 2×3、prior-stratum
  root-first paired bootstrap、model-free exact headroom、mechanism checks 与 result-state precedence；
- 全部模型失败/fallback/cap 留在分母；不按中间性能停止、换 root、改 prior/prompt/checkpoint、选择
  lineage 或重跑低分 key；
- 原始服务器数据与有限回传边界。

改变以上任何一项都必须停止，将执行标记为 scientific deviation，并建立新协议；不能静默沿用 v1。

Stage 4B 只 qualification 过 switch-position cells；本阶段扩展到 fresh initial/corridor/post-door forks。
阴性 composite result 不能单独归因于 Reader、belief 或 JEPA。64-root CI 只适用于登记 composite
population，不代表独立 L2/L3 topology 超总体。

## 可以根据服务器适配的工程项

- Python、PyTorch、Transformers、PEFT、CUDA 与 attention backend 的兼容版本；
- Qwen/PEFT/V-JEPA/P0/V2 的等价加载 API；
- CPU、单卡、多卡、容器、Slurm、job array、batch 与不改变语义的并行；
- 模型/cache/log/artifact 的绝对路径，以及持久 state root 的服务器位置；
- 不改变 inputs、首次输出、冻结权重、schedule、分母和评分的性能优化；
- 相同 freeze 下对从未 claim 的 key 做故障恢复。

不要求 clean Git、指定 GPU、单卡、指定绝对目录、离线 cache 或框架内部 tensor 名称。记录实际环境；
只有工程变化会改变科学比较时才停止。

## 执行前核对

- Stage 5 capsule 的唯一状态确为 `QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE`，并与本次 runtime
  指定身份一致；其 Stage 5 source、Protocol C 三工件、Qwen identity、prompt、三 adapter 集、Stage 4B
  四项来源、Stage 4/4B implementation 与全部六 stack binding receipts 必须逐项复算一致；服务器路径和
  runtime-config bytes 不作科学身份；
- Stage 4B capsule 的唯一状态确为 `QUALIFIED_STABLE_RULE_JEPA_PIPELINE`，并与 underlying
  freeze/score/selection binding 一致；
- Protocol C freeze、score、completion confirmation 属同一次完整正式执行；
- 三个 Reader adapters、各自 tokenizer、prompt/schema、decode contract 与 Stage 5 binding 一致，均为
  eval/frozen；
- Stage 4B freeze、score、selection 与 P0/V2/V-JEPA checkpoint lineage 一致，三条 Stage 6 lineage
  全部可读且冻结；
- Procedural registry 精确产生配置登记的 64 roots，canonical pair/composite identity exclusion、可解性、D4、prior
  strata/top balance 与 model-free exact challenge audit 全部通过；
- Schedule 精确包含 384 blocks/1536 trajectories，四臂执行位置在每条 lineage 内平衡；
- Reader-visible、planner-visible allowlist 不含 hidden mapping、gold/future state、oracle action/distance 或
  predicted-as-factual fields；
- 持久 state root 与 `run_nonce` 在第一项 formal call 前冻结，恢复时不能更换空 journals；Reader 在
  generate 前 claim，JEPA chosen action 在对应真实 `env.step` 前落 immutable leaf；
- 所有持有 runtime/freeze 上下文的命令均会强制其 output 位于 `state_root` 之外；`invalid-score`
  不读取 freeze，执行 Agent 也必须将它写入外部 artifact 目录。`state_root` 只用于 marker、
  Reader/decision journals 和 trajectory leaves；
- execution audit 从示例复制填写，scientific deviations 与 unresolved incidents 不得手工归零。

这些检查应在模型效果可见前完成。Model-free exact assay 只验证 challenge headroom，不允许据其筛 root。

## 运行与恢复

按 CLI `--help` 提供的 `audit → freeze → exact-challenge → run → score → capsule` 顺序执行有效路径。
服务器可以把完整 roster 拆成 batch/job array，但完整 key 集、block 内 arm order、配对和 first-result
semantics 不变；JSONL 的物理行顺序不是科学条件。

Reader finalized key 只能复用首次保存结果；从未 claim 的 query 可以执行。Reader claim 已持久化但
final 缺失表示首次输出归属不可判，必须记 unresolved infrastructure incident 并停止，禁止再次采样。
JEPA 已落盘 decision leaf 只能复用；没有 leaf 时，官方 runner 尚未执行对应真实动作，可在同一 binding
下计算并在 `env.step` 前落盘。已有完整 trajectory 不得因低分覆盖。

区分两类失败：

- `UNKNOWN`、format/rejection/timeout、invalid/no-plan、fallback、action cap、episode failure 是模型
  outcome，按配置保留在分母；
- OOM、进程崩溃、模型文件缺失、未产生登记 key 是基础设施未完成，修复后只补从未 claim 的 key。

Scorer 必须验证 freeze/binding、完整 fixed denominator、共享 receipt 条件、信息防火墙和 execution
audit，再从服务器 raw artifacts 重放真实动作、factual events、Reader updates、belief transitions、JEPA
routes 与 cost。不要手工拼 score/capsule，不用截图替代 scorer 输出。

只有确认属于执行合同失败、因而不能产生可信 formal score 时，才运行 `invalid-score`。Reason 必须从以下
闭集选择且与实际故障一致：

- `scientific_binding_contract_failed`；
- `execution_audit_contract_failed`；
- `formal_roster_contract_failed`；
- `trajectory_replay_contract_failed`；
- `exact_headroom_contract_failed`。

可读且符合 schema 的 execution audit 应通过可选 `--execution-audit` 绑定；audit 自身不可读时省略该参数，
不得伪造空 audit。Reader/JEPA 表现差、primary 为负、CI 跨零、机制不通过或某条 lineage 不稳定，均应由
完整 valid score 的其余七个状态表达，绝不能转成 invalid。

Valid capsule 必须提供并由命令重放/绑定九个来源：scientific freeze、Stage 5 qualified capsule、Stage 4B
qualified capsule、root manifest、formal schedule、execution receipt、trajectories、exact headroom 与
formal score 实际使用的 execution audit。Invalid capsule 只允许 score、scientific freeze 与 execution
receipt 三个输入来源，再指定 output；其他七个 valid-only 参数应省略。若 freeze 或 execution receipt
根本不存在，最小 invalid capsule 无法形成，应报告基础设施阻塞，不能手工造工件。

## 最终产出与回传

服务器内部保留 freeze、root manifest、schedule、exact challenge、1536 trajectories、逐动作 RGB/events、
prompts、Reader raw outputs、query/decision receipts、首次结果 journals、latents、checkpoints、execution
audit、formal 或 invalid score、bootstrap draws、logs 与 capsule。

只向用户原样转达：

1. 本包正式 CLI 生成并通过 schema 验证的有限 capsule；
2. capsule SHA-256；
3. 一句话实际运行环境摘要；
4. scientific deviation、resolved/unresolved infrastructure incident 数量；
5. capsule 的唯一 result state。

不要回传 raw root/event/prompt/RGB/latent/output/path/checkpoint/log/seed list/bootstrap draws，不要手工扩写
更强结论。若服务器政策不允许复制 JSON 文件，则按 `RESULT_CAPSULE.zh.md` 逐字段转达同一有限内容。
