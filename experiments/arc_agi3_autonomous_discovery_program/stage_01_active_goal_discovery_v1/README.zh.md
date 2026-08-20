# Stage 1A：已知动力学下的主动目标发现

本包是 ARC-AGI-3 自主发现主线的第一份正式实验包。它只检验一个窄问题：在
SwitchDoor 的公共状态和物理机制完全已知、唯一隐藏量是绿/蓝哪个目标会成功时，
exact-belief planner 能否低成本获得事实反馈、更新 belief、完成 L1，并把 belief 带到
fresh L2。

本实验不训练模型，不调用 LLM，不使用 JEPA，也不从 RGB 推断物理。完整科学合同只见
`EXPERIMENT_PROTOCOL.zh.md`；唯一机器事实源是 `config/experiment.json`；服务器适配
边界见 `CLAUDE.md`。

## 包含内容

```text
config/experiment.json          唯一机器科学配置
src/switchdoor_stage1a/         环境、数据、策略、闭环、评分、报告
tests/test_core.py              核心科学合同测试
SERVER_RETURN_TEMPLATE.zh.md    唯一服务器回传文档的字段合同
```

运行生成的数据与结果默认放在 `data/`、`artifacts/`，二者不进入 Git。服务器应保留
这些原始工件，但最后只把 `STAGE_01_SERVER_RETURN.zh.md` 传回。

## 本地最短检查

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest
python3 -m switchdoor_stage1a validate-config
python3 -m switchdoor_stage1a smoke
```

`smoke` 会在临时目录为两个面板各生成每因子格一个 dyad，完整运行一个 dyad 的全部
注册行并逐步 replay。它只证明参考实现可运行，不是正式结果。

## 服务器正式顺序

### 1. Development

```bash
python3 -m switchdoor_stage1a generate-data --split development
python3 -m switchdoor_stage1a verify-data --split development

python3 -m switchdoor_stage1a run-panel \
  --panel core_uniform --split development \
  --shard-index 0 --shard-count 1 \
  --output artifacts/development/core.rows.jsonl.gz

python3 -m switchdoor_stage1a run-panel \
  --panel prior_conditioned_goal_ordering --split development \
  --shard-index 0 --shard-count 1 \
  --output artifacts/development/ordering.rows.jsonl.gz
```

可以改变 `--shard-count` 并发运行；一个 shard 必须包含完整 dyad block。Development
只用于实现调试和运行健康检查，不改变确认阈值、eligibility 或正式问题。

### 2. Selection 与冻结

```bash
python3 -m switchdoor_stage1a generate-data --split selection
python3 -m switchdoor_stage1a verify-data --split selection

# 按与 development 相同方式运行两个 selection panel，然后各冻结一次 baseline：
python3 -m switchdoor_stage1a select-baseline \
  --panel core_uniform \
  --rows artifacts/selection/core.rows.jsonl.gz \
  --output artifacts/selection/core_selection.json

python3 -m switchdoor_stage1a select-baseline \
  --panel prior_conditioned_goal_ordering \
  --rows artifacts/selection/ordering.rows.jsonl.gz \
  --output artifacts/selection/ordering_selection.json
```

如使用多 shard，对每个 shard 重复提供 `--rows`。Selection 只选择一次最强非 oracle
描述性基线；主对手始终是协议注册的 arm，不能在 confirmation 后更换。

### 3. Fresh confirmation

完成服务器兼容适配、测试和 selection 后冻结实现，再单独生成 confirmation：

```bash
python3 -m switchdoor_stage1a generate-data --split confirmation
python3 -m switchdoor_stage1a verify-data

# 按同样方式完整运行两个 confirmation panel，然后：
python3 -m switchdoor_stage1a score-confirmation \
  --core-rows artifacts/confirmation/core.rows.jsonl.gz \
  --ordering-rows artifacts/confirmation/ordering.rows.jsonl.gz \
  --core-selection-rows artifacts/selection/core.rows.jsonl.gz \
  --ordering-selection-rows artifacts/selection/ordering.rows.jsonl.gz \
  --core-selection-receipt artifacts/selection/core_selection.json \
  --ordering-selection-receipt artifacts/selection/ordering_selection.json \
  --runtime-metadata artifacts/runtime_metadata.json \
  --output-dir artifacts/final
```

正式评分会逐行 replay confirmation，也会重新校验 selection row 文件的 digest 和 pooled
baseline 结果。selection receipt 冻结 config、协议与 Python 科学实现的组合 digest；两个
confirmation banks 都必须晚于两个 selection receipt 中较晚的时间生成。Git commit 变化会在
报告中显示，但只要组合 digest 不变，不把与科学实现无关的 commit 变化误判为协议偏差。
`--runtime-metadata` 是正式评分必需输入；即使没有适配、偏差或 incident，也必须按下文
分别提供一条显式 `NONE`，renderer 不会自行猜测服务器没有发生这些情况。

最终唯一回传文件为：

```text
artifacts/final/STAGE_01_SERVER_RETURN.zh.md
```

服务器可改 Python/依赖、路径、并发、存储格式、流式评分和调度实现；只要公共输入语义、
注册 row IDs、RNG 域、dyad 配对、策略公式、动作预算和评分结果保持一致，并把适配写入
最终 Markdown。
