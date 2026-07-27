# Qwen3.5-9B 原生视觉隐藏规则推断与 Thinking 配对 MVP

本目录是一套可审计、可交接的轻量实验包。目录名中的 `2b` 和 `v1` 只是历史
遗留，不代表当前正式模型或协议。当前 v3 回答三个很窄的问题：

1. 完全不训练的 `Qwen/Qwen3.5-9B`，能否从按动作对齐的 Switch-Door RGB 图片历史中读出两个隐藏规则参数？
2. 在同一 checkpoint、同一输入和同一 greedy decoder 下，Qwen 官方 hard
   switch 的 thinking-on 是否优于 thinking-off？
3. 在视觉路径完全冻结且训练、dev、final 均固定为 non-thinking 的前提下，
   只给语言主干添加 LoRA，能否稳定优于 **frozen non-thinking**？

当前完整协议 ID 是
`qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3`。Stage A 的
thinking-off/on 都运行六条件，且两臂预测规则都由固定 executor 计算 private
probes；Qwen rule-use 模型调用只运行 frozen-off 和三个 non-thinking LoRA
seed，frozen-on 不增加第二个 rule-use thinking 因子。

模型看到的是多张按时间排列的游戏图片、帧间动作、已知的规则字段及候选值。模型必须只输出：

```json
{
  "switch_mapping": "same_color",
  "door_response": "toggle"
}
```

这不是完整 ARC-AGI-3 实验，也不是开放代码生成、JEPA、EM 或视频生成实验。
即使结果很好，结论也只能限定为：在这个固定的四配置合成环境和冻结的
deterministic greedy 解码下，Qwen3.5-9B 是否能够完成
`RGB history → 隐藏规则参数`、hard-switch thinking 是否产生配对增益，以及
non-thinking 语言侧 LoRA 是否相对 frozen-off 带来留出集增益。它不是对
Qwen3.5 官方推荐 sampling 配方下最高能力的测量。

## 当前交付状态：v3 本地无模型验收通过，真实 v3 服务器运行尚未开始

当前 v3 沿用 v2 修复后的数据设计、生成与审计底座，但会按 v3 当前全部
科学输入重新生成新的不可变 prepared release，并从底层 evidence 独立重算
G0–G4（含新增 G3T），拒绝伪 PASS、篡改 predictions
和错误分母；仓库内的
`switchdoor_mvp.reference_adapter:build_handlers` 覆盖全部 12 个 stage，
包含 Stage A、G5、三 seed LoRA、final 六条件、private probes、rule-use、
bootstrap、决策和报告。Formal CLI 会在 import adapter 以前先重验 release、
当前 checkout 与全部 adapter/helper 源码；reference adapter 还冻结并现场
复核 environment lock、最大 9-frame 输入、clean-base identity、完整训练
结果和原 preparation receipts。最大输入检查不只要求有像素张量，还要求
`image_grid_thw.shape == (9, 3)`，防止九帧请求被 Processor 静默漏成少量帧。
G2 还会从落盘 scorer 数据重新证明 1,856 个 private probes 和 16 条
rule-use transition 与各自可见 history 的精确
`world_spec + before_state + action` signature 不相交。LoRA 创建与重载显式
关闭 PEFT 的 adapter dtype 自动提升，并逐 tensor 要求 BF16。

服务器生成的 prepared dataset 目录仍以 `switchdoor-v2-*` 开头；这是数据
artifact schema/dataset-ID 前缀，不是当前协议版本，也不允许复用历史 v2
release、prediction、attestation 或 checkpoint。

这不等于真实 Qwen 实验已经完成。本机没有加载该 checkpoint、CUDA 或执行
LoRA；服务器 Claude Code 仍须填写真实环境、安装兼容依赖并让
`SERVER_PREFLIGHT`、`MODEL_COMPATIBILITY` 和后续现场 gates 全部通过。环境
不满足时会生成 blocker，不能手工填写 PASS 或换模型绕过。

当前 v3 checkout 已完成 199/199 项本地无模型测试，0 failure、0 error；
其中完整 12-stage fake-runtime 路径已由端到端测试覆盖。该验收证明的是代码、
数据合同、thinking on/off 配对顺序、scorer、统计和发布链路能够自洽运行，
不代表已经加载真实 9B checkpoint，也不包含任何 Qwen、H800 或 LoRA 成绩。

2026-07-25 的下列 v1 验收记录已被 2026-07-27 的可解性审计废止，仅保留
为历史记录；不得用于 v2/v3 release 或实验结论：

- 当前 checkout 的 130 项单元/合同测试全部通过；
- 正式规模的合成 prepared tree 已独立生成两次，均为 116 个 scenario
  group、464 条 episode 和 32 个 agent-on-switch perception fixture；
- 两次生成得到相同的语义 SHA-256
  `a6902c4b47a4b988bc8776a846c8f4e1658a28ce0793392bd1042abf67ee1b8e`；
- 两次生成得到相同的 artifact manifest SHA-256
  `c621bcff2931447183a1c78998ade62de5e2b9098c80c8602830ebd6748555da`。

v2 的修复原因与历史核验标准见
`docs/12_V2_SOLVABILITY_REMEDIATION_AND_AUDIT.zh.md`。v1 prepared data、
prediction、attestation、checkpoint 和上述哈希全部禁止复用。它们不是
Qwen、G3/G3T/G4、Stage A 或 LoRA 的实验结果。

v2 checkout 曾完成本地无模型验收：155/155 测试通过；正式规模
prepared tree 在两个全新目录中独立生成并逐文件完全一致。当前有效的
semantic SHA-256 为
`28e0101559655e799d72dc339da811b4b5296a1161588b297e7331922cb9c686`，
artifact-manifest SHA-256 为
`b068acddc7a05f82644966b124d5a087e1d46effa421e39c24d8762a2b0a93dd`。
完整数量、攻击测试和边界见 `docs/12_V2_SOLVABILITY_REMEDIATION_AND_AUDIT.zh.md`
第 13 节。这仍不是服务器上的真实模型结果，也不能替代 v3 的重新冻结、重新
生成和重新验收。v3 的新增科学合同见
`docs/13_V3_9B_THINKING_ABLATION.zh.md`。

## 1. 先理解整个实验

Switch-Door 是一个确定性的 7×7 网格环境，包含 agent、红蓝开关、红蓝门、墙壁和终点。程序结构是已知的，只隐藏两个二元参数：

| 字段 | 候选值 | 含义 |
|---|---|---|
| `switch_mapping` | `same_color` / `cross_color` | 开关控制同色门或异色门 |
| `door_response` | `open_only` / `toggle` | 门只会打开，或每次触发都切换开闭 |

两个字段形成 C0–C3 四种配置。每个 scenario group 固定相同地图、对象位置、agent 起点、动作模板和 renderer，再分别运行四种配置。因此组内四条 episode 只在隐藏规则上不同；整个 group 是统计上的独立单位，不能把同一组的四条轨迹当成四个独立场景。

每条候选 history 都要用 C0–C3 穷举重放。只有完整图像对应的符号状态轨迹恰好与一个规则兼容时，该数据才允许进入实验。

私有行为探针不是把 history 原样再考一次。每条 episode 固定 4 个未见、
可达且规则敏感的
executor 输入，其签名由 `world_spec + before_state + action` 唯一决定，必须
与该 episode 的所有可见 transition 完全不相交且 panel 内不重复。4 个
probe 只先形成一个 episode 分数，统计独立单位仍是 scenario group。

## 2. 实验顺序

正式顺序由 `config/protocol.json` 冻结：

```text
静态合同检查
→ 服务器预检
→ Qwen 接口兼容性检查
→ 生成数据
→ G0–G2：环境、可辨识性、泄漏审计
→ G3/G3T：frozen thinking-off 单帧视觉与时序视觉
→ G4：frozen thinking-on Oracle-symbolic
→ 冻结 release signature
→ Stage A：thinking-off 与 thinking-on 的双六条件冻结配对裸测
→ G5：4 个完整 scenario group、共 16 条训练样本的 LoRA tiny-overfit
→ Stage B：三个 non-thinking LoRA seed
→ 同一 final 上相对 frozen-off 的 LoRA 正式评测
→ 统计与报告
```

最重要的顺序约束是：**Stage A 的 thinking-off 与 thinking-on 两套正式
frozen 输出和评分均完成并封存以前，不得执行任何 optimizer step。** Stage A
前只允许在独立子解释器中检查 LoRA 模块是否能够注入；不得创建 optimizer，
子进程必须完全退出。Stage A 随后从磁盘重新加载干净的 base checkpoint。

Thinking-on 不是把现有四候选约束前简单改成 `enable_thinking=true`。它先在
固定预算内生成并闭合 `</think>`，随后沿同一自回归前缀进入与 off 完全相同的
四候选 JSON 解码。两种 frozen 模式均为 greedy、无 sampling、零 retry。
LoRA 的训练、dev checkpoint 选择和 final 推理全部固定为 non-thinking；
LoRA 唯一合法基线是 frozen-off。

只要 G0–G4（含 G3T）通过，即使 Stage A 接近随机水平，也继续执行 G5；G5 通过后继续 Stage B。这是为了得到完整的训练前后配对结果。若 G5 失败，则停止正式 LoRA，而不是临时搜索超参数。

服务器环境若在 preflight 后安装/升级包或改变 CUDA/driver/GPU，不得沿用旧
environment lock 直接 resume。应登记新的 environment deviation ID，使
server hash/preparation signature 改变，并从 preflight 新开 preparation。
模型资产也会在 compatibility、G3/G3T/G4、freeze 和 formal 入口重复重哈希。

## 3. 目录导航

```text
handoff/      Claude Code 起始入口、机器可读包清单和全仓源文件哈希
config/       冻结科学协议、renderer、输出 Schema 和服务器配置模板
docs/         背景、数据合同、模型合同、评测、交接和变更控制
prompts/      正式 Prompt；内容会进入 release signature
src/          环境、数据、模型、训练、评测与编排实现
tests/        合同、单元、泄漏和微型端到端测试
scripts/      环境安装、smoke、release 核查和服务器入口
prepared/     服务器生成的数据；正式内容不提交 Git
runs/         服务器生成的运行产物；正式内容不提交 Git
```

服务器先阅读交付说明，随后按
`handoff/PACKAGE_MANIFEST.json.authoritative_read_order` 阅读当前合同：

1. `handoff/README.zh.md`：收到仓库后的第一个入口；
2. `CLAUDE.md`：Claude Code 执行边界；
3. `config/protocol.json` 与 `config/protocol.lock.json`：机器协议与锁；
4. `docs/PROVENANCE_AND_DECISIONS.zh.md`：自包含的来源和批准决策；
5. `docs/13_V3_9B_THINKING_ABLATION.zh.md`：当前 v3 增量合同；
6. `docs/05_SERVER_HANDOFF_AND_RUNBOOK.zh.md`：服务器落地步骤。

`docs/00`–`10` 的其他文档按具体问题查阅，不要求开始前顺序通读。
`docs/11_FINAL_CROSSCHECK_2026-07-25.zh.md` 和
`docs/12_V2_SOLVABILITY_REMEDIATION_AND_AUDIT.zh.md` 都只是历史审计，不能
作为当前执行依据。

## 4. 科学协议与服务器配置必须分开

`config/protocol.json` 冻结模型 revision、规则空间、数据量、Prompt、解码、gates、LoRA 配方、seeds、controls、metrics 和统计方法；`config/protocol.lock.json` 防止它被无意修改。服务器 Claude Code 不得因为显存、包版本或运行方便而覆盖这些字段。

由于本地无法知道服务器的精确 Python、CUDA、GPU、缓存和调度环境，`config/server.example.json` 中故意保留 `CHECK_REQUIRED_ABSOLUTE_PATH`。服务器操作者复制它为不提交 Git 的 `config/server.local.json`，然后只填写环境信息。

允许因服务器环境调整：

- Python 可执行文件和绝对路径；
- 模型缓存、prepared 和 runs 路径；
- GPU 可见编号、评测卡和最多并行 LoRA job 数；
- dataloader worker；
- attention backend，只要数值语义和输入顺序不变；
- device-map 策略、gradient checkpointing 与预期 GPU 名字符串；
- micro batch 与 gradient accumulation 的拆分原则上是服务器白名单字段，乘积必须保持 effective batch size 16；但当前审计实现只支持 `micro_batch_size=1`，其他拆分只有在补齐等价 collator 和测试后才可使用；
- 无调度器、Slurm 等启动封装；
- 仅在准备阶段是否允许下载。

白名单是封闭的：只能使用 `server.schema.json` 已列出的键和值，不能借 `server.local.json` 添加任意覆盖项。

不得通过服务器配置调整：

- 模型 ID 或 revision；
- 规则定义、数据规模或 split；
- Prompt、Schema、renderer；
- LoRA rank、alpha、学习率、最大步数或 seed；
- checkpoint 选择规则；
- final、controls、probes、指标或门槛；
- Stage A 在任何 optimizer step 之前完成的顺序。

如果环境无法满足冻结协议，应生成 blocker report，而不是静默换模型、量化、降低数据量或删减对照。

## 5. 服务器开始前

以下是意图级步骤；实际命令以最终代码的 `--help` 和服务器 runbook 为准。不要仅凭本文猜测命令行参数。

```bash
cd CHECK_REQUIRED_REPOSITORY_ROOT

cp config/server.example.json config/server.local.json
# 仅填写服务器环境字段，不修改 protocol.json
export PYTHON_BIN=/absolute/path/to/server/python

./scripts/bootstrap_env.sh --help
./scripts/smoke_test.sh --help
./scripts/verify_release.sh --help
./scripts/server_entry.sh --help

# 阅读帮助并准备好服务器 Python 后才显式安装
./scripts/bootstrap_env.sh --execute
./scripts/smoke_test.sh
```

`bootstrap_env.sh` 只有收到精确的 `--execute` 才以 editable/no-deps 方式安装本地包，不安装 Torch 或 CUDA 相关依赖。服务器 Claude Code 还应使用
`"$PYTHON_BIN" -m switchdoor_mvp --help` 及各子命令 `--help`，再决定与当前环境匹配的具体命令。若脚本、CLI 或依赖与本文不一致，先把差异归类为：

- `ENVIRONMENT_ADAPTATION`：允许的环境适配；
- `IMPLEMENTATION_BUG`：代码没有实现已冻结合同；
- `SCIENTIFIC_PROTOCOL_CHANGE`：会改变研究问题或比较的修改。

前两类可以在测试和记录充分时处理；第三类必须停止并请求新协议审批。

当前 Python CLI 提供的稳定能力是：

```text
validate
preflight [--cuda]
prepare-data [--mini]
audit-data
build-gate-attestation
freeze-release
model-locks
evaluate-rgb --processor-lock ...
select-checkpoints
mock-smoke
run-phase
resolve-blocker
```

`--protocol` 和 `--server` 是全局参数；若显式传入，必须写在子命令之前，例如
`"$PYTHON_BIN" -m switchdoor_mvp --protocol ... --server ... prepare-data`。

`run-phase` 要求 `module:function` 形式的 stage-adapter factory。标准实验应使用
仓库内的 `switchdoor_mvp.reference_adapter:build_handlers`：它把 gate、
scorer、selector 和全部 12 个 stage 保留在仓库，只把路径、CUDA 兼容环境
和外层 scheduler 留给服务器。服务器若需要 Slurm、容器或进程包装，应优先
在参考 adapter 外层处理。自定义 adapter 只能做不改变科学语义的环境包装，
其入口和所有会影响行为的 helper 源文件都必须进入 release signature；缺少
handler、漏锁源码或改变 gate/scorer/样本/顺序都会 fail closed。具体接口见
`docs/10_REFERENCE_ADAPTER.zh.md`、服务器 runbook 和 `orchestrator.py`。

Formal 不会先 import 再检查：它先重验 release 中全部 source records、当前
checkout 执行源码和所有 adapter/helper 的绝对路径/hash，之后才允许调用
factory。Preparation 还会把稳定 environment lock、最大 8-action/9-frame
compatibility report，以及原 preparation root/receipts binding 一起冻结；
formal 模型阶段和最终报告会现场复核这些来源。

`resolve-blocker` 只用于归档代码已经标记为 recoverable、且根因已被人工或
自动化审计修复的 blocker；它不会自动重试。恢复只发生在完整 stage 边界，
当前 v3 不支持从某个 optimizer step 续训。

若进程只是在 state snapshot 提交后、receipt 提交前崩溃，显式 `--resume`
可以识别唯一 next-stage orphan，把原 state 按 hash 归档到
`crash_recovery/` 后回到最后一个 receipt 边界重跑；其他 state 分歧仍拒绝。

若单独调用 `freeze-release`，必须用至少一个 `--adapter-source` 把实际
adapter 源文件纳入 release signature。标准 `run-phase` 会自动绑定入口
adapter；后续 formal phase 会现场复核该源文件 hash。
若 adapter 拆成多个科学相关源文件，应重复传入该参数。不要只锁入口模块、
却把会改变 stage 行为的辅助文件留在签名之外。

## 6. 怎样判断结果

每个 frozen mode 存在值得继续研究的信号，需要同时满足：

```text
Normal-RGB Exact Match ≥ 50%
并且
比 Blank、Final-frame-only、Cross-episode 中最强者高 ≥ 15 个百分点
并且该 control margin 的 paired bootstrap 下界 > 0
```

推荐 thinking-on 还额外要求：Normal 的 on−off 平均增益至少 10 个百分点，
且 on−off paired bootstrap 下界大于 0。

Action-shuffle 仍然报告为动作依赖诊断，但不进入 15 个百分点硬门：在本任务中，连续帧本身就可能显示门的变化，动作文字被打乱后模型仍有机会仅凭视觉变化推断规则，因此它不是与其他三项同等强的“无有效证据”对照。

LoRA 产生初步稳定增益，需要同时满足：

- 三个 seed 中至少两个优于 frozen non-thinking；
- 三 seed 平均 Exact Match 增益至少 15 个百分点；
- 以 scenario group 为单位的 paired bootstrap 95% 区间下界大于 0；
- LoRA Normal-RGB 比 Blank、Final-frame-only、Cross-episode 三项中三 seed 平均后的最强者高至少 15 个百分点；
- 上述 control margin 的 paired bootstrap 下界大于 0；
- 固定 128 条 final 分母上的 executor private-probe episode success 平均增益至少 10 个百分点；每条 episode 的四个 probe 全对才记为成功。

这些是本 pilot 的决策标准，不是普适科学定律。只要数据、gates 和运行合同都有效，低分也是有效负结果：它说明本 checkpoint、Prompt 与任务协议下没有观察到目标能力，但不能否定更大 VLM、JEPA 或完整项目方向。

## 7. 不能宣称什么

无论实验结果如何，报告不得声称：

- 已解决 ARC-AGI-3；
- 已证明 JEPA 有用或无用；
- 已实现开放式程序综合；
- 已验证 EM、自训练或视频生成；
- 已证明通用游戏理解；
- 固定 executor 成功等同于 Qwen 自己会利用显式规则。

显式规则是否能影响 Qwen 自己的下一状态预测，由独立的 16 条 rule-use probe 诊断；它与固定 executor 的行为正确性必须分开报告。

## 8. 来源依据

仓库内的 `docs/PROVENANCE_AND_DECISIONS.zh.md` 是唯一由
`config/protocol.json::provenance` 直接绑定的人类可读来源记录；其路径和
SHA-256 会随其他科学源码进入 release signature。

原始会议纪要和早期实验计划不是模型输入、训练数据或服务器运行依赖，无须
复制到服务器或公开仓库。来源记录仅保留它们的文件身份、哈希和已经批准的
决策摘要。

会议形成了“先裸测、再少量训练、显式规则需继续参与预测、初期不要混入所有
模块”的主线；Qwen3.5-9B、Switch-Door、四配置、数据规模、thinking hard
switch 配对、non-thinking LoRA 和本轮不使用 JEPA，是为落实主线而在会后
冻结的具体实验选择。
