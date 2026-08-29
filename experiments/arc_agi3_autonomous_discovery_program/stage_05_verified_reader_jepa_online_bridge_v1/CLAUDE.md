# 给服务器 Claude Code 的 Stage 5 执行合同

## 任务

完整执行 Stage 5：绑定并冻结既有 Reader 与 Stage 4B artifacts，完成 6-cell Bridge
interface census，再完成 64 fresh L3 roots 上的 delayed 正式四臂实验、评分和有限结果
capsule。无论中间性能好坏都跑完并报告。

运行前依次阅读：

1. `EXPERIMENT_PROTOCOL.zh.md`
2. `config/experiment.json`
3. `README.zh.md`
4. `RESULT_CAPSULE.zh.md`

`config/experiment.json` 是种子、枚举、分母、随机化、penalty 和资格规则的唯一机器事实源。
服务器 runtime 文件只填写环境绑定，不能覆盖科学配置。

## 不可自行改变的科学项

- 唯一问题、delayed 正式面板、Bridge 仅为 6-cell interface census 的角色；
- 64 个 fresh L3 canonical roots 是唯一独立单位，且与登记排除集不重叠；
- 四臂 `oracle_rule_from_start_jepa`、`exact_online_event_jepa`、
  `qwen_online_verified_jepa`、`reader_output_blocked_blind_jepa` 及其唯一差异；
- 四臂共享同一真实 diagnostic acquisition prefix、probe 和反馈；所得 token 在相同 mapping
  下传入同一个独立登记的 L3 counterfactual decision cell；两者不构成连续 episode，JEPA
  不选 probe；
- 冻结 Qwen3.5-9B 与 Experiment A LoRA seeds 0/1/2，沿用既有 prompt、严格 JSON
  parser 和 evidence verifier；
- 冻结 Stage 4B P0/V2，并完整执行 3 initialization/readout × 2 order 的 6 个 JEPA
  stacks；
- 每个 conditioned checkpoint 与同 stack 的 blind checkpoint 必须是严格 paired lineage；
- Qwen 臂只能经 post-feedback Reader → parser → verifier 更新。不得调用
  `Event.implied_rule()`、真 mapping 或手写规则替它更新；
- `UNKNOWN`、拒绝、格式错、timeout、缺失输出始终使用 paired blind；不得用两个
  conditioned branches 的混合冒充 blind；
- Qwen 与 blocked 臂共享同一次 Reader 原始调用，blocked 只屏蔽其 planner effect；
- 模型预测不得进入 factual event ledger 或 belief；所有组件 optimizer updates 为零；
- fixed denominator、penalized primitive action cost、primary blocked−Qwen 对比、root-first
  stratified paired bootstrap 和 result-state 规则；
- 每个 formal root 只使用一个预注册 Stage4B-qualified decision cell；JEPA 只选择一次 first
  action，之后由 evaluator-private deterministic exact scorer 计算真实 successor 的
  `1 + private-oracle shortest remaining length`，不做递归 JEPA rollout；
- model/no-action failure 按配置使用 registered decision state 的 private-oracle shortest
  remaining length 的固定倍数 penalty；
- 该 private oracle 只用于 evaluator 的固定预算与评分，绝不进入 Reader/JEPA 输入或控制流；
- 所有模型失败留在分母，不按性能提前停止，不按中间分数换 root、template、stack、prompt、
  checkpoint 或重跑子集；
- 对外只返回有限 capsule，不返回受限服务器原始数据。

改变以上任一项必须标为新协议或科学偏差；不能静默继续沿用本 protocol ID。

## 可以根据服务器适配的工程项

- Python、PyTorch、Transformers、CUDA 和 attention backend 的兼容版本；
- 单卡、多卡、容器、Slurm、job array、批处理与不改变语义的并行方式；
- 模型缓存、artifact、日志和 runtime 配置的绝对路径；
- `execution_state_root` 的服务器绝对路径；一旦本次执行开始便不得修改；
- Qwen/PEFT/V-JEPA 的兼容加载 API；
- 断点恢复：finalized key 只复用 journal 中的首次结果，从未 claim 的 key 可以执行；
- 不改变输入、模型状态、随机化、分母或评分语义的性能优化。

无需 clean Git、固定 GPU 型号、固定卡数、固定绝对路径或离线缓存。记录实际环境即可；
只有工程差异改变科学比较时才记为 scientific deviation。

## 执行前必须核对

- Protocol C freeze、score 与 `protocol_c_confirmation_receipt.json` 必须逐 hash 组成同一次
  `PROTOCOL_C_CONFIRMATION_COMPLETE` 正式运行；confirmation receipt 必须绑定完整 execution
  receipt、phase journal 和登记分母；
- Reader 三个 adapter 的模型、prompt/schema 与 Experiment A receipt 一致，且为 eval/frozen；
- token budget 必须由三个实际 adapter 目录中的 tokenizer 计算；每个登记 prompt 的 token IDs
  必须三者完全相同，不能改用 base-model tokenizer 的近似计数；scorer 会在加载 JEPA 前逐调用
  重算，不能只信 acquisition 自报整数；
- 两个 `run-*-acquisitions` 命令都必须使用 `--execution-receipt-output`；逐调用 attestation
  必须绑定实际 event/prompt/raw-output/load receipt、decode budget 与调用数，不能用只含 load
  receipt 的手写文件替代；
- 两个 `run-*-decisions` 命令也都必须使用 `--execution-receipt-output`；逐 decision
  attestation 必须绑定 pre-model claim、首次 finalized decision row 与完整 raw decision
  JSONL；`score` 必须接收并验证 Bridge/formal 两份 decision execution receipt；
- P0/V2 selection identity 与 Stage 4B 正式结果一致，6 组 conditioned/blind checkpoint 和
  readout receipt 全部可读、冻结且 lineage 配对；
- procedural registry 恰产生配置规定的 fresh L3 roots，canonical orbit 排除检查通过；
- history templates 经真实环境逐步执行，probe 前不泄漏 mapping，probe 后事件可由 verifier
  grounding；
- 同一 paired block 的四臂引用完全相同的 acquisition receipt；
- Reader-visible 和 planner-visible 字段 allowlist 不含 hidden mapping、gold、future、distance
  或预测事件；
- Bridge 恰覆盖登记 6 cells，且其行不会进入 delayed primary 统计；
- Bridge 标记 `promotion_eligible=false`；
- formal raw keys、每个 block 的 frozen arm position、expected denominator 和 scorer 预期一致：decision rows 应由
  `64 roots × 2 mappings × 4 arms × 6 JEPA stacks` 推导，unique Reader calls 应由
  `64 roots × 2 mappings × 3 Reader seeds × 2 query points` 推导；不得把复用 receipt 重复
  计数。

JSONL 和 attestation 的物理行顺序可以因 batch/job array/恢复而改变；完整验证必须按稳定 key
而非行号对齐，不得改变登记 key 集合、block 内 arm position 或配对关系。两个
`run-*-decisions` 命令都必须接收对应 `--reader-execution`，先验证 acquisition 与逐调用
attestation，再加载 JEPA。独立 JEPA replay 要求 action、route、rule、status、真实 cost 与
防火墙完全一致；有限 score/latent-hash 末位差只记诊断，不自行增加阈值。V-JEPA 输出必须
经过 Stage 4B 的 float16 cache interface round-trip。

runtime 必须提供一个由服务器选择的持久绝对 `execution_state_root`；官方 runner 会在该路径
下确定性创建
`.switchdoor-stage5-reader-query-journal-v1/` 和
`.switchdoor-stage5-decision-journal-v1/`。移动或复制 runtime 文件时仍须保持该字段不变；同一
执行及恢复不得换空 journal。Finalized key 只能复用其中的首次 bytes/row；claim 已持久化但
final 缺失表示结果归属不再可判，必须记 unresolved infrastructure incident 并停止，禁止重发；
只有从未 claim 的 key 才可调用模型。Scorer 会读取并逐 key 核对实际 journal leaves，而不只
验证可由 raw rows 自算的 sidecar。两个 journal 含 Reader raw output、root/decision identity 等
受限数据，只能保留在服务器，不得提交 Git、打包或回传。

运行结束复制填写 `config/execution_audit.example.json`。已解决且未改变科学语义的工程故障只
增加 resolved infrastructure count；scientific deviation 或 unresolved incident 非零时，
scorer 必须返回登记的 invalid 状态，不能手工归零。

模型效果差不能阻止正式运行。只有无法修复的合同破坏才暂停；先区分“缺少完整登记行的基础
设施故障”和“已产生但质量差的模型输出”。前者应恢复完整 key，后者按 penalty 留在分母。

## 最终产出

服务器内部保留完整 acquisition、Reader output、Reader/decision execution receipts、两个隐藏
journal、decision rows、模型 artifacts、日志和 bootstrap draws。只向用户转达
`RESULT_CAPSULE.zh.md` 定义的机器生成 capsule，以及：

- 一句话实际运行环境摘要；
- scientific deviation 数量及是否为零；
- scorer 最终 result state。

不要自由改写 capsule 的结论，也不要以截图代替机器 capsule。若服务器政策不允许复制 JSON
文件，则逐字段转达 capsule 中允许公开的有限内容，仍不得转达 root/event/prompt/path 等原始
信息。
