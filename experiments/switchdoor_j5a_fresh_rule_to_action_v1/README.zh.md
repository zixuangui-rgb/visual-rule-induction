# SwitchDoor J5A：新鲜规则到行为验证

J5A 要回答的核心问题很简单：

> 在一批前面实验从未用过的新游戏布局上，先从视觉证据读出隐藏规则，再把这份规则原样交给固定规划器，整条接口能否可靠工作？它是否仍优于同一模型直接看 RGB？

本实验不训练新模型。J4C 的结果已经按事前规则选出
`structured_observed_support`：observed 为 227/256（88.67%），predicted 为 211/256
（82.42%）。选择依据只是较高的点估计；两者差异的 95% CI 跨过 0，因此 J5A 不声称
observed 已被证明显著优于 predicted。

## 实验到底做什么

每道题包含一段两次 `INTERACT` 的支持历史 H0→H1→H2：

1. 冻结 V-JEPA encoder 分别编码三张图；
2. 三个冻结 state probes 各自读出一条完整状态轨迹；
3. 同一个冻结 Qwen3.5-9B 分别从 observed 结构化轨迹和 direct RGB 推断两字段规则；
4. 每份模型规则不做人工修复，只推断一次，并原样复用于两个互补任务；
5. 固定 BFS 规划器按候选规则规划，但环境始终按该题真正的 hidden rule 执行；
6. 比较两条 evidence→rule→planner 接口在 64 个新 root 上的成败。

规划器看到的是精确符号任务状态，LLM 不输出 MOVE/INTERACT。因此这一步是“规则产物能否可靠
接上执行器”的验证，还不是端到端视觉闭环，也不能证明 LLM 学会了规划。

## 规模

| split | roots | 规则样本 | 模型请求 | 用途 |
|---|---:|---:|---:|---|
| development | 8 | 32 | 64 | 后端、图片与输出合同联调 |
| confirmation | 64 | 256 | 512 | 一次性正式报告 |

每个样本有一条 observed 请求和一条 direct RGB 请求。正式 confirmation 的 observed 每题读取
H0/H1/H2，共 768 次 support 引用，但只有 192 个不同 PNG，可由哈希缓存复用。这里没有新训练、
LoRA 或性能硬门。

## 当前冻结状态

仓库记录的 J4C 汇总数已经选出 observed，但本地没有服务器生成的原始 J4C `report.json`，因此
不能诚实地预填它的字节哈希。当前状态是：

```text
selected_observed_awaiting_j4c_report_binding
```

服务器拿到真实报告后执行：

```bash
python3 -m j5_rule_to_action freeze-j4c-selection \
  --report /path/to/j4c/report.json
```

命令会核对协议、数据角色、labels 身份、模型、生成配置、64 roots/256 samples、四条路径、
混淆矩阵、observed 227/256、predicted 211/256，以及两候选差异区间与 scorer 内部结果的一致性；
报告 SHA-256 只能从真实文件计算。通过后才原子写入
`frozen_for_formal_run`。这不是性能门，而是防止把另一份结果或另一套前端误接到 J5。

## 服务器最短执行流程

从本目录运行，仓库共享的 `visual_rule_baseline` 位于 `../../src`：

```bash
export PYTHONPATH="src:../../src"

python3 -m j5_rule_to_action summary
python3 -m pytest -q
python3 -m j5_rule_to_action audit-data --data-dir data
python3 -m j5_rule_to_action materialize-probes \
  --output-dir artifacts/probe_heads
python3 -m j5_rule_to_action freeze-j4c-selection \
  --report /path/to/j4c/report.json
```

三个冻结 probe head 已以 base64 文本随包交付，`materialize-probes` 会解码并核对三个
SHA-256。大体积的 V-JEPA 源码和 encoder checkpoint 仍由服务器准备；它们的路径和
device 是工程选择，source commit 和 checkpoint hash 是冻结科学身份。先完整复现 J4C
的 256 条公共 observed payload，并写出机器可读回执。命令会先核对 J4C 自带的
`data/source_receipt.json`，确认这正是绑定报告所用的 64-root/256-sample 公共数据：

```bash
python3 -m j5_rule_to_action check-j4c-observed-parity \
  --j4c-package ../switchdoor_j4c_evidence_path_comparison_v1 \
  --vjepa-source-root /path/to/vjepa2 \
  --encoder-checkpoint /path/to/vjepa2_encoder.pt \
  --probe 2026072901=artifacts/probe_heads/seed_2026072901.pt \
  --probe 2026072902=artifacts/probe_heads/seed_2026072902.pt \
  --probe 2026072903=artifacts/probe_heads/seed_2026072903.pt \
  --feature-cache /path/to/cache \
  --output artifacts/j4c_observed_parity.json
```

不带 `--limit` 时必须恰好复现 256 个唯一 J4C sample，否则不会产生有效回执。这是前端
来源/接口有效性检查，不是模型性能门；回执同时记录 J4C source receipt 与 aligned samples
的 SHA-256，`--limit` 只能用于工程 smoke。

然后生成 development evidence，完成真实模型后端联调：

```bash
python3 -m j5_rule_to_action export-observed-evidence \
  --split development --data-dir data \
  --output artifacts/development_evidence.jsonl \
  --vjepa-source-root /path/to/vjepa2 \
  --encoder-checkpoint /path/to/vjepa2_encoder.pt \
  --probe 2026072901=artifacts/probe_heads/seed_2026072901.pt \
  --probe 2026072902=artifacts/probe_heads/seed_2026072902.pt \
  --probe 2026072903=artifacts/probe_heads/seed_2026072903.pt \
  --feature-cache /path/to/cache

python3 -m j5_rule_to_action validate-evidence \
  --input artifacts/development_evidence.jsonl \
  --split development --data-dir data

python3 -m j5_rule_to_action build-panel \
  --data-dir data --split development \
  --evidence artifacts/development_evidence.jsonl \
  --output artifacts/development_panel

python3 -m j5_rule_to_action audit-panel \
  --data-dir data --split development \
  --evidence artifacts/development_evidence.jsonl \
  --panel-dir artifacts/development_panel
```

服务器可以用参考 `run` adapter，也可以直接产出同一响应合同。development 只修工程接口，不得
据其答案改 prompt、模型、checkpoint、选路或评分。联调完成后，以同一前端生成
confirmation evidence。正式 split 必须同时传入上面的完整 parity 回执和产生该回执的同一份
J4C 公共数据包；exporter 会现场重算 `aligned_samples.jsonl` 的 SHA-256，确认当前数据与回执一致：

```bash
python3 -m j5_rule_to_action export-observed-evidence \
  --split confirmation --data-dir data \
  --output artifacts/confirmation_evidence.jsonl \
  --parity-receipt artifacts/j4c_observed_parity.json \
  --j4c-package ../switchdoor_j4c_evidence_path_comparison_v1 \
  --vjepa-source-root /path/to/vjepa2 \
  --encoder-checkpoint /path/to/vjepa2_encoder.pt \
  --probe 2026072901=artifacts/probe_heads/seed_2026072901.pt \
  --probe 2026072902=artifacts/probe_heads/seed_2026072902.pt \
  --probe 2026072903=artifacts/probe_heads/seed_2026072903.pt \
  --feature-cache /path/to/cache

python3 -m j5_rule_to_action validate-evidence \
  --input artifacts/confirmation_evidence.jsonl \
  --split confirmation --data-dir data

python3 -m j5_rule_to_action build-panel \
  --data-dir data --split confirmation \
  --evidence artifacts/confirmation_evidence.jsonl \
  --output artifacts/confirmation_panel

python3 -m j5_rule_to_action audit-panel \
  --data-dir data --split confirmation \
  --evidence artifacts/confirmation_evidence.jsonl \
  --panel-dir artifacts/confirmation_panel

python3 -m j5_rule_to_action run \
  --panel-dir artifacts/confirmation_panel \
  --runtime config/runtime.local.json \
  --output-dir artifacts/confirmation_run

python3 -m j5_rule_to_action score \
  --data-dir data \
  --panel-dir artifacts/confirmation_panel \
  --evidence artifacts/confirmation_evidence.jsonl \
  --responses artifacts/confirmation_run/responses.jsonl \
  --run-meta artifacts/confirmation_run/run_meta.json \
  --output-dir artifacts/confirmation_report
```

`config/runtime.example.json` 只是 adapter 输入示例，不规定 GPU 数量、并行框架、batch、缓存或
启动方式。服务器 Agent 可以自由适配这些工程项，只需保持请求内容、模型状态、生成配置、
response identity 和固定分母不变。使用参考 runner 前，将示例复制为不跟踪的
`config/runtime.local.json` 并填入服务器 adapter；若替换 transport，则直接产出合同规定的
`responses.jsonl` 和 `run_meta.json`。

## 结果怎么读

主结果是：

```text
selected_structured_rule - direct_rgb_rule
on root_macro_full_rule_gold_optimal_operational_success
```

每个 root 内先平均 C0–C3，再对 64 个 root 做 cluster bootstrap。非法、空白和截断回答计错；
基础设施失败必须补齐原 request 后再评分。报告还会区分截断、非截断解析失败、字段错误、无计划、
任务目标失败和重规划恢复。

当前两种任务按构造让 committed full-rule gold-optimal success 与完整规则 exact 等价。因此主
指标是 fresh 规则识别的功能投影和接口验证，不是一项脱离规则 exact 的新行为能力。

## 文件导航

```text
config/experiment.json       唯一机器可读科学事实源
EXPERIMENT_PROTOCOL.zh.md    完整研究设计、统计与结论边界
INTERFACE_CONTRACTS.zh.md    observed evidence 与 response 精确格式
CLAUDE.md                    服务器 Claude Code 交接边界
src/j5_rule_to_action/       参考实现
tests/                       合同、泄漏、对照和端到端测试
data/                        已生成的新鲜公开资产与 scorer-only 真值
frozen_assets/probe_heads/  三个冻结 probe 的可验证 base64 交付件
upstream/                    前序布局轨道登记表
```

只有数据泄漏、错配、数据不可解、对照失效、分母被改变或运行证据不完整等会使实验无效。低分、
无提升、恒猜或置信区间跨零都必须照常完整报告。
