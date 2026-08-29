# Stage 6：连续 belief 修正 × 冻结 JEPA

本包把前序阶段已经分别验证过的组件放进同一条**物理连续的三关 episode**：

```text
当前真实 RGB
→ public parser / choice-state controller
→ 冻结 P0/V2 对每条候选规则独立预测并评分
→ 执行一项真实动作
→ 新 RGB 与 factual event
→ 首次 informative 的真实 INTERACT 后，把以它结尾的同关最近至多 3 条事件交给冻结 Reader
→ parser + verifier
→ 更新 belief，再规划下一项真实动作
```

本阶段不训练任何模块。唯一正式问题是：在 closed two-rule belief 中，把 verified Reader
update 真正写入多候选 controller，能否相对“执行同一 Reader、但阻断其 belief update”的严格
配对对照，降低完整 episode 的 penalized primitive action cost。

## 本轮相对 Stage 5 新增了什么

Stage 5 已证明 verified Reader token 能改变独立 L3 cell 上的一次冻结 JEPA 决策，但 acquisition
与 decision cell 不是连续轨迹。Stage 6 不重复 Reader 格式验证或 JEPA 选型，而是只补上尚未回答的
系统问题：同一 engine clone 中持续执行“真实动作 → 观测 → 事实更新 → belief 修正 → JEPA 重规划”，
并让 belief 与 factual ledger 跨 diagnostic、execution 1、execution 2 三关保留。

本包复用：

- Stage 3 的低成本 diagnostic / 高成本 execution challenge 与连续环境；
- Stage 5 冻结的 Qwen3.5-9B + Experiment A LoRA Reader、strict JSON parser 和 evidence verifier；
- Stage 4B 已资格化的 P0 predictor、V2 readout 与冻结 V-JEPA 接口。

所有组件 `optimizer_updates=0`。JEPA 不递归 rollout；每次决策都从最新真实 RGB 重新编码。

## 四个严格配对 arms

| arm | 初始 belief | 真实反馈后的处理 | 角色 |
| --- | --- | --- | --- |
| `online_multi_belief_jepa` | uniform 或登记的 2/3–1/3 两候选 prior | 首次决定性事件的 accepted Reader evidence 才收缩到 singleton | 主要处理臂 |
| `reader_update_blocked_multi_belief_jepa` | 与 online 完全相同 | 同一首次 Reader acquisition 仍执行并保存，但 update 永不进入 planner | 主要对照臂 |
| `reactive_map_jepa` | 按登记 MAP / tie-break 取 singleton | 首次决定性事件仍经同一 Reader+verifier 修正 | 反应式诊断 |
| `oracle_singleton_jepa` | evaluator-private 真规则 singleton | 始终保持真规则 | 特权诊断上界 |

每条非 oracle trajectory 只有一次登记 acquisition：首次被 public verifier 判为 informative 的真实
`INTERACT`。完整 append-only factual ledger 继续跨关保存并用于 provenance；Reader-visible evidence
window 则事前固定为**同一关内、以该决定性事件结尾的最近至多 3 条真实事件**。这与 Stage 5
shortest bridge 的两次移动＋一次交互形状对齐，不做运行时截断，也不反复塞入全历史。因此继承的 1024-token
合同不会随三关轨迹增长。`UNKNOWN`、rejected、format error、timeout 或
非决定性结果都保持原 belief、留在固定分母，后续 informative 事件不重问。

Online 与 blocked 在该首次事件及 prompt bytes 完全相同时必须共享同一次 Reader 原始调用；行动一旦
分叉，各自继续真实 episode，禁止共享另一臂的新事实。

多候选规划分别计算各候选规则下的 successor latent 与 V2 scalar score，再按 belief weights 聚合
**标量**。禁止平均互斥规则的 latents，也禁止让预测事件更新 factual ledger 或 belief。公开 geometry
router 只负责登记 choice states 之外的确定性移动；规则相关选择由冻结 JEPA 接口作出。Diagnostic 红
开关处，online/blocked 仅在两候选的冻结 INTERACT successor identities 不同时执行一次真实 probe；
reactive/oracle 跳过该可选 probe。该固定 disagreement trigger 不声称是最优 VOI。

## 设计与分析摘要

- 64 个 fresh canonical composite roots 是唯一独立统计单位；
- 每个 root 含 two mapping twins 与 Stage 5 事前指定的 three primary-order Reader/JEPA lineages；
- 每个 `root × mapping × lineage` 是一个四臂 paired block，共 384 blocks、1536 trajectories；
- 32 个 uniform-prior roots 与 32 个 skew-prior roots 事前冻结；skew top 在 lineage 内精确平衡，
  mapping twins 共享 top，因此同一组中恰有正确与错误初始偏置；
- 主差为 `blocked episode cost − online episode cost`；正值表示在线修正节省动作；
- 先在 root 内平均两 mappings 与三 lineages，再按 prior stratum 对 64 roots 做 paired bootstrap；
- model-free exact challenge headroom 是独立机制资格检查，不是一个 formal arm；
- 无性能提前停止。Reader/JEPA 失败、fallback、未完成 episode 的登记 penalty 都留在固定分母。

Stage 6 会把 Stage 4B 冻结 JEPA 从既有 switch-position cells 扩展到 fresh route forks；这是本阶段
新检验的 composite deployment，阴性结果不能单独定位到 Reader、belief 或 JEPA。置信区间只适用于
登记的 64 个 composite roots，不外推到独立 L2/L3 topology 超总体。

机器可判定的 root、seed、枚举、分母、随机化、cap、bootstrap 与 result-state 优先级只来自
`config/experiment.json`。完整科学合同见 `EXPERIMENT_PROTOCOL.zh.md`。

## 最短执行顺序

1. 安装 Stage 3、Stage 5 及本包，运行测试；
2. 复制 `config/runtime.example.json`，绑定已经资格化的 Stage 5 capsule、Protocol C、Reader adapters、
   Stage 4B qualified capsule、freeze/score/selection 与 checkpoint 根；
3. 运行 population/design/exact-challenge preflight；随后由 `freeze` 绑定 upstream、runtime 与完整 roster；
4. 完成所有四臂连续 trajectories；模型表现差不能缩短 roster；
5. 填写 execution audit；合同有效时由正式 scorer 深度重放并生成 score 与有限 capsule；只有发生登记的
   执行合同失败时才走 `invalid-score` 路径。

参考安装：

```bash
uv sync --extra reader --extra test
uv run pytest
uv run switchdoor-stage6 --help
```

参考正式命令（先填写 `config/runtime.json`，并使用一个尚无同名输出的 artifact 目录）：

```bash
uv run switchdoor-stage6 audit \
  --output artifacts/preflight-audit.json

uv run switchdoor-stage6 freeze \
  --runtime config/runtime.json \
  --output artifacts/scientific-freeze.json \
  --root-manifest artifacts/root-manifest.json \
  --schedule artifacts/formal-schedule.json

uv run switchdoor-stage6 exact-challenge \
  --freeze artifacts/scientific-freeze.json \
  --output artifacts/exact-headroom.jsonl

uv run switchdoor-stage6 run \
  --runtime config/runtime.json \
  --freeze artifacts/scientific-freeze.json \
  --output artifacts/trajectories.jsonl \
  --execution-receipt artifacts/execution-receipt.json

cp config/execution_audit.example.json artifacts/execution-audit.json
# 按实际运行填写 execution-audit；不得手工隐去 deviation 或 incident。

uv run switchdoor-stage6 score \
  --freeze artifacts/scientific-freeze.json \
  --execution-receipt artifacts/execution-receipt.json \
  --trajectories artifacts/trajectories.jsonl \
  --exact-headroom artifacts/exact-headroom.jsonl \
  --execution-audit artifacts/execution-audit.json \
  --output artifacts/formal-score.json

uv run switchdoor-stage6 capsule \
  --score artifacts/formal-score.json \
  --scientific-freeze artifacts/scientific-freeze.json \
  --stage5-qualified-capsule /ABSOLUTE/SAME_STAGE5_CAPSULE_AS_RUNTIME.json \
  --stage4b-qualified-capsule /ABSOLUTE/SAME_STAGE4B_CAPSULE_AS_RUNTIME.json \
  --root-manifest artifacts/root-manifest.json \
  --formal-schedule artifacts/formal-schedule.json \
  --execution-receipt artifacts/execution-receipt.json \
  --trajectories artifacts/trajectories.jsonl \
  --exact-headroom artifacts/exact-headroom.jsonl \
  --execution-audit artifacts/execution-audit.json \
  --output artifacts/result-capsule.json
```

如果发生真实的执行合同失败，不能伪造 performance row，也不能把模型负结果改称 invalid。选择且只选择
一个与实际故障相符的闭集 reason code；若 execution audit 本身仍可被 schema 读取，则一并绑定：

```bash
uv run switchdoor-stage6 invalid-score \
  --reason trajectory_replay_contract_failed \
  --execution-audit artifacts/execution-audit.json \
  --output artifacts/invalid-score.json

uv run switchdoor-stage6 capsule \
  --score artifacts/invalid-score.json \
  --scientific-freeze artifacts/scientific-freeze.json \
  --execution-receipt artifacts/execution-receipt.json \
  --output artifacts/invalid-result-capsule.json
```

五个允许的 reason codes 以 `invalid-score --help` 为准：
`scientific_binding_contract_failed`、`execution_audit_contract_failed`、
`formal_roster_contract_failed`、`trajectory_replay_contract_failed`、
`exact_headroom_contract_failed`。`--execution-audit` 在 invalid 路径可省略；它不可读时不要伪造一份空文件。
若 scientific freeze 或 execution receipt 根本没有产生，则 invalid capsule 的最小来源也不完整，应报告
基础设施阻塞，不能手工造 capsule。

Valid `capsule` 会重放并绑定九个 source artifacts；命令中的两个 qualified-capsule 参数必须与
runtime/freeze 绑定的同一 bytes 对应，`--execution-audit` 必须是 formal score 实际使用的同一文件。
Invalid `capsule` 仍只接收 score、scientific freeze、execution receipt 和 output，不得附带未经验证的
formal metrics。所有正式输出均 create-once；不要覆盖已有结果或通过新目录重跑低分 keys。实际参数以
`switchdoor-stage6 --help` 为准。
服务器可以适配 CUDA、依赖、模型加载、batch、Slurm、GPU 数量和路径，但不得改变科学配置。具体授权
边界见 `CLAUDE.md`。

## 服务器数据边界

raw trajectories、逐动作 RGB/event、prompt、Reader 原始输出、root identity、latents、checkpoint、
路径、日志、bootstrap draws 和首次结果 journal 全部留在服务器。只转达 scorer 生成且通过 schema
校验的有限 capsule、capsule SHA、简短运行环境摘要和偏差/incident 数量；格式见
`RESULT_CAPSULE.zh.md`。

## 结论上限

完整阳性最多说明：在本协议的 fresh、确定性、完全可见、closed two-rule 三关 SwitchDoor 中，
冻结 Reader/verifier 的真实反馈修正与冻结一步 Action-JEPA 组成连续回路后，相对阻断同一更新降低了
完整 episode 动作成本，并在三条冻结 lineage 上方向一致。

它不证明开放规则生成、LLM 概率校准、raw-RGB LLM 感知、verifier 错误认证后的恢复、JEPA 单组件
因果必要性、多步 latent planning、端到端联合训练或一般 ARC-AGI-3 能力。
