# Stage 1B-replay：冻结历史上的 belief reader 替代

本包只做 replay，不包含正式 live 实验。它把 Stage 1A `active_goal_main` 生成的真实
L1 历史先永久冻结，再让 T7+HistoryGRU 在 fresh L2 第一次规划前读取一次；随后仍使用
Stage 1A 已冻结的已知动力学、planner、router、事实 updater、action cap 和 scorer。

完整科学合同见 `EXPERIMENT_PROTOCOL.zh.md`，唯一机器事实源是
`config/experiment.json`，服务器适配边界见 `CLAUDE.md`。本地测试和 smoke 只证明
参考实现自洽，不是 reader 结果。

## 文件

```text
config/experiment.json                 唯一机器科学配置
src/switchdoor_stage1b_replay/         数据、绑定、T7 cache、训练、replay、评分、报告
tests/test_core.py                     核心有效性测试
SERVER_RETURN_TEMPLATE.zh.md           唯一服务器回传文档字段合同
```

运行工件默认写入 `data/` 和 `artifacts/`，不进入 Git。服务器应保留 raw roots、
prefixes、frames、T7 logits、checkpoints、rows、receipts 和 score payload；最终只传回
`STAGE_01B_REPLAY_SERVER_RETURN.zh.md`。

## 本地最短检查

从本目录运行：

```bash
python3 -m pip install -e ../stage_01_active_goal_discovery_v1
python3 -m pip install -e '.[test]'
python3 -m pytest
python3 -m switchdoor_stage1b_replay validate-config
python3 -m switchdoor_stage1b_replay smoke
```

`smoke` 使用明确标记的 synthetic T7 logits 和 tiny 非正式 roots；formal scorer 会拒绝
这些工件。

## 服务器正式顺序

先准备 train/selection。`STAGE1A_BASE` 指向服务器保留的 Stage 1A 实验目录，
`V33_CHECKPOINTS` 含五个已冻结 V3.3 `seed_*.pt`；`V33_SOURCE` 是历史 renderer
源码目录。V-JEPA 权重和源码位置由服务器决定。

```bash
python3 -m switchdoor_stage1b_replay prepare \
  --split train --split selection \
  --stage1a-base "$STAGE1A_BASE" \
  --v33-source-root "$V33_SOURCE"

python3 -m switchdoor_stage1b_replay cache-reader-logits \
  --split train --split selection \
  --stage1a-base "$STAGE1A_BASE" \
  --v33-source-root "$V33_SOURCE" \
  --v33-checkpoint-dir "$V33_CHECKPOINTS" \
  --vjepa-source-root "$VJEPA_SOURCE" \
  --vjepa-checkpoint "$VJEPA_CHECKPOINT" \
  --device "$DEVICE"

python3 -m switchdoor_stage1b_replay train-readers \
  --stage1a-base "$STAGE1A_BASE" \
  --v33-source-root "$V33_SOURCE" \
  --v33-checkpoint-dir "$V33_CHECKPOINTS" \
  --device "$DEVICE"

python3 -m switchdoor_stage1b_replay freeze-reader \
  --stage1a-base "$STAGE1A_BASE" \
  --v33-source-root "$V33_SOURCE" \
  --v33-checkpoint-dir "$V33_CHECKPOINTS"
```

全局 freeze 完成后才生成 confirmation：

```bash
python3 -m switchdoor_stage1b_replay prepare \
  --split confirmation \
  --stage1a-base "$STAGE1A_BASE" \
  --v33-source-root "$V33_SOURCE" \
  --freeze-receipt artifacts/reader_freeze.json

python3 -m switchdoor_stage1b_replay cache-reader-logits \
  --split confirmation \
  --stage1a-base "$STAGE1A_BASE" \
  --v33-source-root "$V33_SOURCE" \
  --v33-checkpoint-dir "$V33_CHECKPOINTS" \
  --vjepa-source-root "$VJEPA_SOURCE" \
  --vjepa-checkpoint "$VJEPA_CHECKPOINT" \
  --device "$DEVICE" \
  --freeze-receipt artifacts/reader_freeze.json

python3 -m switchdoor_stage1b_replay run-replay \
  --split confirmation \
  --stage1a-base "$STAGE1A_BASE" \
  --v33-source-root "$V33_SOURCE" \
  --v33-checkpoint-dir "$V33_CHECKPOINTS" \
  --freeze-receipt artifacts/reader_freeze.json \
  --output artifacts/confirmation/replay.rows.jsonl.gz

cp examples/runtime_metadata.json artifacts/runtime_metadata.json
# 根据真实环境填写三类 ledger；没有事项也保留显式 NONE。

python3 -m switchdoor_stage1b_replay score-confirmation \
  --rows artifacts/confirmation/replay.rows.jsonl.gz \
  --stage1a-base "$STAGE1A_BASE" \
  --v33-source-root "$V33_SOURCE" \
  --v33-checkpoint-dir "$V33_CHECKPOINTS" \
  --freeze-receipt artifacts/reader_freeze.json \
  --runtime-metadata artifacts/runtime_metadata.json \
  --output artifacts/final/STAGE_01B_REPLAY_SERVER_RETURN.zh.md
```

`prepare`、cache 和 replay 均支持服务器选择的输出目录、device、batch、worker 与
sharding；正式 row identity、完整分母和配对语义不能改变。若服务器选择流式/并行重写，
先用 tiny data 做 golden parity，再在 freeze 前完成改写并记录。

正式 confirmation 的 `prepare` 必须在同一命令里生成两个注册 panel，并会先原子消费
freeze receipt 的一次性 opening 状态；即使生成随后因基础设施故障中断，也不得恢复旧
receipt 另抽 roots，应保留 incident 并在新协议运行中重启。`score-confirmation` 会用冻结
reader 重新计算全部 rows，因此服务器可分片运行，但不能只靠手写 receipt 跳过 replay parity。

## 结果边界

最高结果只说明：在注册的冻结 Stage 1A 公共历史上，reader 能为 fresh L2 初始化一个
足以驱动已知动力学 planner 的 post-feedback 二元 belief。它不说明 reader 能处理自己的
live 轨迹，不说明模型学会物理，不证明 JEPA 必要，也不支持开放规则或 ARC-AGI-3。
只有 `QUALIFIED_STAGE1B_REPLAY` 才进入另行注册的 Stage 1B-live。
