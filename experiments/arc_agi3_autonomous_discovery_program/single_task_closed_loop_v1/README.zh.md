# SwitchDoor 单任务闭环 v1

本目录规划两个小而独立的正式实验，用真实 RGB 交互分别验证：

1. L1 历史能否被 reader 读成可验证规则，并在 exact dynamics/planner 下改善 L2/L3；
2. 在 oracle typed rule 下，一个 tiny effect predictor 是否能拟合完整有限 effect 表并真的
   消费规则输入。

状态：**代码包与科学协议已提供，尚无正式训练或 confirmation 结果。** 在线环境、Web 端、
单元测试和 scripted smoke 都只是 readiness 工件，不是模型能力证据。

## 文件导航

- [`config/experiment.json`](config/experiment.json)：唯一机器科学事实源；精确样本数、seed、
  arms、指标和决策规则都在这里。
- [`EXPERIMENT_PROTOCOL.zh.md`](EXPERIMENT_PROTOCOL.zh.md)：人类可读科学合同。
- [`CLAUDE.md`](CLAUDE.md)：服务器执行 Agent 的不可修改项与工程自由度。
- [`config/runtime.example.json`](config/runtime.example.json)：可按服务器环境填写的运行示例，
  不是科学配置。
- [`SERVER_RETURN_TEMPLATE.zh.md`](SERVER_RETURN_TEMPLATE.zh.md)：唯一正式回传模板。
- [`STAGE_GOALS.zh.md`](STAGE_GOALS.zh.md)：阶段目标背景。
- `src/switchdoor_ab/topology.py`：具有 D4 前结构变化的 v2 root registry 与资格化审计。
- `src/switchdoor_ab/experiment_a.py`：Reader + exact dynamics/planner 闭环与两个机制 assay。
- `src/switchdoor_ab/experiment_b.py`：120-cell typed-effect MLP、rule-blind 与 exact-next。
- [`environment/three_level_switchdoor_generator_v1/`](environment/three_level_switchdoor_generator_v1/)：
  冻结物理、renderer、live API 与 Web 体验端；v2 复用其实现而不复制第二套物理。

同目录的 `rule_conditioned_predictor_baseline_v1/` 是较早的独立参考包，不是本 A/B 包的科学
事实源或执行入口；正式运行只使用本目录顶层 `config/`、`src/`、`tests/` 和上述命令。

## 最短执行顺序

```text
资格化 canonical-topology-v2
→ 按 base root 冻结 train/development/confirmation
→ 协议 A 与协议 B 可并行训练和开发
→ 分别冻结 checkpoint、scorer、arms 和运行顺序
→ 只暴露一次 confirmation
→ A 做 root-first 配对分析；B 做完整有限表 census
→ 返回一份 SERVER_RETURN Markdown
```

协议 A、B 不联合训练；未来 learned 端到端协议 C 不属于本包。低分和负结果必须完整运行并
报告，只有泄漏、split、配对、固定分母或身份绑定被破坏时才停止。

安装与最短命令见下文；精确样本数和 seed 仍只以 `experiment.json` 为准。

## 安装与资格化

核心环境与 topology 审计不需要 PyTorch；A、B 的训练依赖分别放在可选 extra 中：

```bash
python -m pip install -e environment/three_level_switchdoor_generator_v1
python -m pip install -e '.[test,experiment-a]'
switchdoor-ab audit-config
switchdoor-ab audit-topology --exhaustive-d4
switchdoor-ab audit-reader-signatures
pytest tests environment/three_level_switchdoor_generator_v1/tests
```

`audit` 和测试通过只表示代码与数据合同 ready，不是 learned model 结果。服务器可按实际
CUDA/Transformers 环境改安装方式，但应记录适配，不能修改 `experiment.json` 的科学项。

## 协议 A：Reader LoRA

先生成 train/development 事实历史；`root_id` 只写入数据 provenance，不进入 Reader prompt：

```bash
switchdoor-ab prepare-a-data --split train --output artifacts/a_data/train.jsonl
switchdoor-ab prepare-a-data --split development --output artifacts/a_data/development.jsonl
switchdoor-ab train-a \
  --train-jsonl artifacts/a_data/train.jsonl \
  --output artifacts/a_reader \
  --model-source /服务器上的/Qwen3.5-9B \
  --base-model-identity 'Qwen/Qwen3.5-9B@<实际不可变revision>'
```

先在 development 完整演练并冻结 binding；确认无协议偏差后，才运行一次 confirmation：

```bash
switchdoor-ab run-a \
  --split development \
  --adapter-root artifacts/a_reader \
  --model-source /服务器上的/Qwen3.5-9B \
  --base-model-identity 'Qwen/Qwen3.5-9B@<实际不可变revision>' \
  --output artifacts/a_development.jsonl

switchdoor-ab freeze-a \
  --adapter-root artifacts/a_reader \
  --train-jsonl artifacts/a_data/train.jsonl \
  --base-model-identity 'Qwen/Qwen3.5-9B@<实际不可变revision>' \
  --output artifacts/a_confirmation_freeze.json

switchdoor-ab run-a \
  --split confirmation \
  --adapter-root artifacts/a_reader \
  --model-source /服务器上的/Qwen3.5-9B \
  --base-model-identity 'Qwen/Qwen3.5-9B@<实际不可变revision>' \
  --freeze-manifest artifacts/a_confirmation_freeze.json \
  --output artifacts/a_confirmation.jsonl

switchdoor-ab score-a \
  --input artifacts/a_confirmation.jsonl \
  --assays artifacts/a_confirmation.assays.json \
  --freeze-manifest artifacts/a_confirmation_freeze.json \
  --adapter-root artifacts/a_reader \
  --output artifacts/a_confirmation_score.json
```

Reader 实际只看到抽象公开事件序列，不看到 root 或原始 RGB。所有 arms 的 L1 planner 都先
完成注册的红开关交互，再允许规划直达 goal；该策略由 topology 穷举审计和 scorer trace
重放共同约束。Reader 只在 L1 初始及 L1 `INTERACT` 后调用；Full Carry 在 L2/L3 直接消费
保留的 verified belief，Level Reset 清空后保持 `UNKNOWN`，两者下游都不再查询 Reader。
登记数据在每个 split 都只有 10 个唯一 model-visible prompt（`1/1/4/4`
四种 view），三组 split 的 10 个签名完全重合；
History Swap 也只有 4 个唯一 prompt pair。因此 Reader assay 是**训练见过的有限事件接口功能
拟合 census**，不是 held-out history/root 泛化。参考 runner 每个 seed 只查询这 10 个唯一
assay prompt，并复用其中 8 个 informative 输出组成 4 对 History Swap；不得把重复 root 上的
相同 prompt 当成额外样本或给 Reader assay 报采样区间。真正的 A 主比较仍在未用于训练的
canonical downstream roots 上完成，并按 root-first 分析。正式 episode 只触发 train 集合内的
9 个签名（每个 learned arm cell 恰 2 次 L1 call）。`audit-reader-signatures` 会穷举全部 root
生成的离线四-view RGB 历史，并让真正的三关 runner 回放每个 split 的 8 个唯一 informative
签名 × 两个 learned arms；这覆盖所有 9 个唯一正式签名，同时避免重复运行统计上等价的 root。

`freeze-a` 会穷举 D4 资格化并绑定训练 JSONL、三个 adapter、prompt、科学配置和实现源码；同一
freeze 只允许生成一个完成 receipt。CLI 的 Transformers `max_time=120` 是软上限，服务器
Claude Code 仍必须用独立进程实现 120 秒硬超时，并把 timeout cell 留在原分母。若需要断点
恢复，只能补齐同一 freeze 下尚未完成的注册 cell，不能改 prompt、checkpoint、seed 或只重跑
模型答错的 cell；参考 CLI 为保持简洁不实现流式恢复。deterministic parser/planner 的无 trace
停止属于基础设施缺 cell，正式 scorer 会拒绝，必须原样恢复后再评分。

`smoke-a` 使用能直接读事实语义的 scripted control，只用于检查三关闭环，不得作为 Reader
结果：

```bash
switchdoor-ab smoke-a --roots 1 --output artifacts/a_scripted_smoke.jsonl
```

## 协议 B：有限 effect 表

```bash
python -m pip install -e '.[experiment-b]'
switchdoor-ab train-b --output artifacts/b_effect_predictor
```

该命令分别训练容量匹配的 rule-conditioned / rule-blind 三 seed MLP，并运行 exact-next 与
6 个配对 rule-flip cells。它同时写出 840 行逐 cell prediction（两个 learned arms × 三 seed
× 120，加 exact-next 120）及 checkpoint identity。输出是完整有限训练表上的功能拟合 census，
不是 held-out 泛化。

## 正式回传

服务器 Claude Code 可以补充调度、超时封装、断点恢复与大工件路径，但不得改变输入边界、
arms、分母、seed、scorer 或 confirmation 规则。最终只填写并返回
[`SERVER_RETURN_TEMPLATE.zh.md`](SERVER_RETURN_TEMPLATE.zh.md)，并把 raw rows、checkpoint、日志
和 incident ledger 保留在服务器。
