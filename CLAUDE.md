# 服务器 Claude Code 执行合同

仓库目录名不是实验身份；唯一有效的正式协议是
`qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3`。
目标不是“尽量跑出高分”，而是在未知服务器环境上忠实执行一个已经冻结的、
小型、可审计实验。环境适配可以灵活；科学协议不能静默改变。任何 v1
prepared data、prediction、attestation、checkpoint 或结果都已废止；任何
v2 release/artifact 也不能直接复用为 v3 正式证据。

## 0. 先确认你收到的是完整交付包

本 Git 仓库根目录就是完整服务器交付单元。不要到父目录、开发机其他项目或
外部聊天记录中寻找运行依赖；原始会议纪要与早期计划已经被整理为仓库内的
来源与决策记录，不是额外输入。

在做任何修改、安装、下载、数据生成或模型加载以前，从仓库根目录运行：

```bash
python3 scripts/verify_handoff.py --require-clean
git status --short --branch
git rev-parse HEAD
```

第一条命令必须输出 `HANDOFF_VERIFICATION_PASS`。若失败，保存错误并停止；
不要通过删除检查、重写哈希或修改科学协议来让它通过。交付包的简明结构与
服务器现场仍需补齐的内容见 `handoff/README.zh.md`。

## 1. 开始工作的必读顺序

在安装、生成数据、加载模型或训练以前，只需先完整阅读四个当前入口：

1. `config/protocol.json` 与 `config/protocol.lock.json`
2. `docs/PROVENANCE_AND_DECISIONS.zh.md`
3. `docs/13_V3_9B_THINKING_ABLATION.zh.md`
4. `docs/05_SERVER_HANDOFF_AND_RUNBOOK.zh.md`

然后运行当前 checkout 的静态测试和 `--help`。`README.zh.md` 与
`docs/00`–`10` 是按主题查询的详细参考，不要求在开始前顺序通读。
`docs/12_V2_SOLVABILITY_REMEDIATION_AND_AUDIT.zh.md` 和
`docs/11_FINAL_CROSSCHECK_2026-07-25.zh.md` 都只是历史审计，不能覆盖 v3。
文档描述的是合同与意图，实际命令必须从当前代码确认，不能凭空创造参数。

遇到具体问题时再读取对应参考：数据看 `docs/02`，模型/LoRA 看 `docs/03`，
统计看 `docs/04`，恢复看 `docs/06`，检查清单看 `docs/07`，实现映射看
`docs/10`。不要因为文档多而重写第二套执行器。

当前 `gate_validation.py` 已从 prepared tree 和原始 prediction evidence
确定性重算 G0–G4，`freeze-release` 会再次调用该 validator；不要手写 PASS、
计数或分母。`build-gate-attestation` 只能从真实 evidence 生成 attestation。

正式 `run-phase` 默认且推荐使用
`switchdoor_mvp.reference_adapter:build_handlers`。它已覆盖 preparation 和
formal 的全部 12 个 stage；不要在服务器重新实现另一套 gate、scorer、
selector 或报告逻辑。Slurm、容器、路径和进程分配应作为外层环境包装。只有
确有兼容性需要时才写自定义 adapter/runtime hook，并且只能改变环境接线；
入口及所有 helper 源文件必须冻结进 release signature，任何科学语义变化都
按新协议处理。

Formal CLI 会在 import adapter/factory 以前，先完整验证 release、当前
checkout 执行源码和所有 adapter/helper 的绝对路径与 SHA-256。不要把有
行为影响的 helper 留出 freeze，也不要依赖 import side effect 改运行合同。
仓库内 `docs/PROVENANCE_AND_DECISIONS.zh.md` 同样进入科学源码集合；原始
会议纪要和早期计划不是服务器依赖，不要向服务器索取或绕过本地决策记录。

开发机的 v2 历史验收数字只记录在
`docs/12_V2_SOLVABILITY_REMEDIATION_AND_AUDIT.zh.md`，并且必须与当前
checkout 的最终测试报告一致后才可引用。它们不是 Qwen/GPU/LoRA 结果。
服务器必须对收到的 checkout 重跑测试、重建或严格复核 prepared data，并
生成服务器自己的 v3 release；不得因为目录名或缓存中存在 v1/v2 而复用旧
prepared data、model lock、prediction、attestation 或 checkpoint。

## 2. 首要不变量

- 唯一正式模型是 `Qwen/Qwen3.5-9B`。
- 精确 revision 是 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。
- 不允许 fallback 模型，不允许量化替代 BF16。
- PEFT 创建和 adapter 重载必须显式
  `autocast_adapter_dtype=False`；所有可训练 LoRA tensor 必须逐项审计为
  BF16，不能接受默认 FP32 upcast。
- 本轮没有 JEPA、DINO、自定义 projector、EM、代码生成或视频生成。
- Stage A 必须先完成并封存 frozen thinking-off 与 thinking-on 的双六条件
  配对面板，之后才允许任何 LoRA optimizer step。
- Stage A 前的 adapter compatibility smoke 必须在独立子解释器中执行且不创建 optimizer；子进程完全退出后才能继续。
- Stage A 必须从磁盘干净重载 base，并证明不存在 LoRA module 和可训练参数。
- G0–G4 通过以后，无论 frozen 分数高低都继续到 G5。
- G5 失败则停止正式 LoRA；不得临时加步数、改学习率或扩大 target modules。
- 每个 `checkpoint × condition × episode` 正式预测只有一次生成、零 retry。
- reasoning 未闭合、耗尽预算或有限答案无效属于可计分的模型输出失败：保存
  原始失败输出到诊断元数据，评分字段强制为空、固定分母计 0、零 retry。
  CUDA、Processor/张量合同、文件或模型资产错误属于基础设施失败：立即
  fail closed，不能伪装成模型答错。每完成一个四题 arm 立即写不可变 journal；
  journal 只用于审计，不能评分或 resume。
- G3/G3T 固定为 clean-base thinking-off；G4 固定为 clean-base
  thinking-on。Stage A 的两种模式都必须运行全部六条件。
- 正式核心 prediction-request 上界是 6480；它不包含
  MODEL_COMPATIBILITY、T20 benchmark，也不是底层 `model.generate()` 调用
  次数。Thinking-on 的一个 request 可包含 reasoning 和有限答案两次底层生成。
- frozen thinking-off 与 thinking-on 的预测规则都必须交给同一固定 executor
  计算 private probes；这一步不增加模型调用。Qwen rule-use 只运行
  frozen thinking-off 和后续三个 non-thinking LoRA seed，禁止为
  frozen thinking-on 增加第二个 rule-use thinking 因子。
- LoRA 的训练编码、dev checkpoint 选择、final 六条件和 rule-use 全部固定为
  non-thinking；LoRA 的唯一合法基线是 frozen thinking-off，禁止从两个
  frozen mode 中择低或择优作为 LoRA 基线。
- private probes 与 rule-use transition 必须按冻结 signature 证明和各自
  history 不相交；任何 overlap/duplicate 都是 G2 阻断项。
- 不得用 final 选择 Prompt、renderer、target modules 或 checkpoint。
- 不得覆盖已完成的正式 stage。
- 同一 phase root 只允许一个 runner；不得绕过 `.phase.lock`/OS `flock`
  并发运行两个 CLI 或 scheduler task。

## 3. CHECK-REQUIRED：服务器必须自行核实

本仓库故意不假设服务器环境。创建 `config/server.local.json` 时逐项核实：

- Python 的绝对路径和版本；
- 当前独立仓库 checkout 根目录的绝对路径；它必须与运行本 CLI 的
  `experiment_root` 一致；
- PyTorch、CUDA、driver 与 GPU 的兼容性；
- BF16 是否真实可用；
- `transformers`、`peft`、`accelerate` 和 `safetensors` 版本；
- 模型权重是否已经完整存在；若需要下载，只能在 preparation 阶段进行；
- 模型和 Processor 的实际 revision、文件 hash 与 chat template；
- Processor 必须与模型同 revision；使用 chat template 和 generation prompt，保持图片按时间顺序，不在 Processor 前缩放 renderer 图片；
- 输入或目标一旦截断必须失败；padding 为 longest，packing 关闭；
- 模型缓存、prepared、runs 的可写路径与磁盘空间；
- 可见 GPU ID、评测 GPU、并行 job 数；
- micro batch 与 accumulation 的乘积是否等于 16；
- 多图片顺序、图片—动作交错、官方 hard-switch
  `enable_thinking=false/true` 是否都与当前 Qwen 实现一致；
- thinking-on 是否能够在冻结预算内闭合 `</think>`，并从同一自回归前缀
  继续进入 tokenizer-exact 四候选答案解码；
- 最大 8 action/9 frame、BF16、无截断请求是否通过，并且
  `image_grid_thw` 恰有 9 行、证明每帧都被 Processor 接收；
- 实际语言主干 `torch.nn.Linear` 名称；
- scheduler/Slurm 的启动和退出行为；
- formal run 是否能够离线。

Preflight 生成的稳定 environment lock 会绑定依赖、Torch/CUDA/driver、
BF16、GPU 能力和 runtime 配置；节点 UUID/GPU 逻辑编号不进入稳定锁。Formal
模型路径会现场重采并比较，包、driver、GPU profile 或 runtime 语义变化时
必须停止。

不要把示例中的 H800 或四张卡当成已经观测到的事实。若实际硬件不同，但支持 BF16 且不要求改变科学协议，可以作为记录完整的环境偏差执行；若必须量化、换 checkpoint、减样本或改变训练配方，则停止。

## 4. 允许的环境适配

下列修改通常属于 `ENVIRONMENT_ADAPTATION`，前提是测试证明科学语义不变，并写入 `change_control.approved_environment_deviations` 和运行环境锁：

- 本地路径、cache、日志路径；
- CUDA 对应的 PyTorch 安装方式；
- 兼容的包小版本；
- `sdpa`、FlashAttention 或 eager backend 的选择；
- GPU 编号和最多并行的 LoRA job 数；
- dataloader worker；
- 单卡串行或多卡并行执行三个彼此独立的 seed；
- micro batch 与 gradient accumulation 的等价拆分；
- `device_map_strategy` 仅可为 `single_gpu` 或 `explicit`，scheduler 仅可为 `none` 或 `slurm`；
- gradient checkpointing 与 `expected_gpu_name_contains` 只能作为记录完整的环境字段；
- Slurm、shell 或容器的启动封装；
- 文件系统原子 rename 的兼容实现；
- 不改变 request 内容、顺序或解码的 Qwen API 适配。

任何环境适配都必须：

1. 有明确原因；
2. 不改 `config/protocol.json` 的科学字段；
3. 通过相关单元与 mini-pipeline 测试；
4. 写入环境锁和 deviation 记录；
5. 在最终报告中披露。

若适配改变了 stable environment lock，绝不能 resolve 后 resume 旧
preparation。为变更登记唯一 deviation ID，保存新的 server overlay，并从
`SERVER_PREFLIGHT` 用新 signature 重开。模型 cache 必须在 compatibility
完成、G3/G3T/G4 前、freeze 前和 formal 入口重复重哈希。

服务器白名单是封闭的；`server.schema.json` 和 `protocol.py` 未允许的额外键一律拒绝。当前训练 collator 只实现 `micro_batch_size=1`。若确需其他 `micro×accumulation=16` 拆分，必须先实现并证明与 group-block 数据顺序、loss mask 和 optimizer-step 语义等价，不能只改 JSON。

## 5. 必须停止并请求审批的改动

以下均属于 `SCIENTIFIC_PROTOCOL_CHANGE`，不得自行执行：

- 换模型、换 revision、量化或从头训练；
- 引入 JEPA、DINO、其他视觉 encoder 或视觉侧可训练参数；
- 修改两字段规则空间、动作语义或 renderer；
- 修改数据量、split、seeds 或 final manifest；
- 修改 Prompt 的科学含义或输出 Schema；
- 修改 LoRA rank、alpha、dropout、学习率、最大步数、三个 seed 或 target-policy；
- 删除或替换 control、private probe、rule-use probe；
- 修改主指标、阈值、bootstrap 或 checkpoint 选择规则；
- 在看到 final 后调参或重跑；
- 在 Stage A 前执行任何 optimizer step；
- 将 final 标签暴露给模型、训练器或调参逻辑。

遇到这类需求时，不要“先跑再说”。生成 `BLOCKER_REPORT.md` 或
`PROPOSED_PROTOCOL_V4.md`，说明原因、影响范围、候选方案和当前已完成 stage，
然后停止。

## 6. 数据隔离

遵守最小权限：

- 模型 runner 只能读取 public manifest、图片、Prompt 和必要模型文件；
- LoRA trainer 只能额外读取 train/dev 标签；
- checkpoint selector 只能读取 dev；
- scorer 才能读取 final 标签、symbolic trace 和 private probes；
- final scorer 输出不能反馈给 Prompt、训练或 checkpoint 选择；
- public 文件名、目录和图片 metadata 不得包含配置、规则、seed 或 split 答案信息。

不要把 private manifest 复制到 public 目录，也不要为了调试把完整 private record 打入模型请求日志。

## 7. 正式状态机

严格按以下状态迁移：

```text
STATIC_CHECKS
SERVER_PREFLIGHT
MODEL_COMPATIBILITY
PREPARE_DATA
G0_G2
G3_G4
FREEZE_RELEASE
STAGE_A_FROZEN
G5
STAGE_B_LORA
FINAL_EVALUATION
REPORT
```

每个 stage 结束后保存：

- 输入 release signature；
- 命令，以及可取得时的 Git commit/dirty 状态（仅作 run 审计元数据）；
- release 中已签名的科学源码逐文件 hash；
- 开始/结束时间；
- 成功、失败或阻塞状态；
- 关键 artifact hash；
- stderr/stdout 或结构化错误；
- stage receipt。

恢复运行只能使用相同 release signature，并且只从最后一个完整
`COMPLETED` stage 边界恢复。若 signature 不同，建立新 run；不要覆盖旧
run。当前 v3 不支持从训练 stage 的某个 optimizer step 续训。

唯一特殊事务恢复是：next-stage state snapshot 已提交而 receipt 尚未提交时
进程崩溃。显式 `--resume` 仅对这一唯一、可验证的 orphan 形状做内容寻址
归档并恢复最后 receipt；多个/错误 snapshot 或合同失败仍 fail closed，不能
借此绕过 `resolve-blocker` 或 gate。

## 8. 模型与训练核查

在 Stage A：

- `requires_grad=True` 参数数量必须为 0；
- module tree 不得包含 adapter/LoRA；
- 使用固定 revision、BF16、无量化；
- thinking-off 使用 `enable_thinking=false` 并直接进入四候选 JSON 解码；
- thinking-on 使用 `enable_thinking=true`，先在冻结 reasoning budget 内生成到
  `</think>`，再沿同一自回归前缀进入同一四候选 JSON 解码；
- 两种模式都使用 `do_sample=false`、`num_beams=1`、retry=0；这只是固定
  greedy hard-switch 对照，不得宣称覆盖官方推荐 sampling 下的最优能力；
- 每条 episode 全新上下文，batch size 1；
- 保存 raw request、最终答案及其 token IDs、thinking-on 的原始 reasoning
  文本/token IDs、闭合/预算状态、parse 状态和资源元数据；这些运行后产物
  由 Stage A receipt 绑定，不可能进入运行前的 release signature。

在 Stage B：

- vision encoder、connector/projector、embedding 和 output head 全部冻结；
- LoRA 只注入预先发现并锁定的语言侧 `torch.nn.Linear`；
- 精确 module name 清单必须在 Stage A final 前锁定；
- loss 只覆盖 assistant 目标 JSON token；
- 训练 chat template、dev checkpoint 选择和 final 推理全部使用
  `enable_thinking=false`；不训练、不蒸馏且不伪造 thinking trace；
- 三个 seed 从同一 base revision 独立初始化；
- 每个 seed 的 `world_size=1`，不得用 DDP 拆分同一个 seed；三个 seed 可以是三个独立单卡 job；
- 训练以 scenario group block 为 shuffle 单位，组内顺序固定 C0、C1、C2、C3；
- optimizer 固定为 `adamw_torch`，betas `(0.9, 0.999)`、epsilon `1e-8`，学习率 scheduler 固定为 linear；
- checkpoint 只由 dev Exact Match 和冻结 tie-breaker 决定；
- G5 和三个正式 seed 的完整 eval schedule、group-block data order、
  optimizer、checkpoint state、adapter tree、序列化 training result 与
  dev selector 必须由仓库代码现场重算，不能信任自定义 runtime 自报；
- 三个 seed 必须通过 `select-checkpoints` 一次性生成不可覆盖的选择
  manifest；LoRA final 只能加载该 manifest 指定的 adapter；
- 每个 seed 都报告，不能只保留最好结果。

## 9. 如何处理失败

先分类，再行动：

- `ENVIRONMENT_FAILURE`：驱动、包、磁盘、路径、scheduler 或 GPU 问题；
- `IMPLEMENTATION_FAILURE`：环境、数据、解析、保存加载、mask 或 scorer 不符合合同；
- `VALIDITY_FAILURE`：G0–G5、泄漏、可辨识性或 Oracle 门失败；
- `MODEL_NEGATIVE_RESULT`：合同有效但目标指标低；
- `PROTOCOL_DEVIATION`：正式执行偏离冻结合同。

前两类可在不改变科学语义的前提下修复并重跑尚未完成的 stage。Validity failure 必须停止后续正式阶段。Model negative result 是需要保留和报告的结果，不应通过调参消除。Protocol deviation 必须披露，并判断是否使确认性结果失效。

## 10. 完成定义

只有以下内容齐全，才可以称为“实验执行完成”：

- 所有必需 gates 有机器可读 receipt；
- frozen thinking-off 与 thinking-on 均在同一 final manifest 上完成六条件、
  并由各自预测规则经固定 executor 完成 private probes；
- frozen thinking-off 完成已登记的 Qwen rule-use subset；frozen thinking-on
  不运行 Qwen rule-use；
- 三个 LoRA seed 均以 non-thinking 在同一 final manifest 上完成六条件、
  private probes 和 rule-use subset；
- 原始回复、解析失败和运行错误未被删除；
- group-level paired bootstrap 可复算；
- 机器最终报告
  `results_summary.json + RESULTS.zh.md + receipts` 已生成并可复算；
- 已用 `docs/08_RESULTS_TEMPLATE.zh.md` 作为人工终审清单复核机器报告，
  未记录的运行日志字段明确标为 `NOT_RECORDED`；
- protocol deviations、环境偏差和禁止声明得到明确披露。

优化分数不是完成定义；忠实、可复算地执行协议才是。

单 seed 或不含 rule-use 的 engineering pilot 只能在 formal 开始前另开、
预先声明为不同的 exploratory phase 和 run root/signature。它不能在当前 v3
frozen formal release 内删 stage/改分母，也不能套用正式 LoRA 稳定性结论。
