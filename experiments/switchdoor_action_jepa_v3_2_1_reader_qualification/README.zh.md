# SwitchDoor Action-JEPA V3.2.1：Reader Qualification

本包只修复并资格认证 V3.2 的单帧 belief 读取接口：

```text
事实 WIN 后继 RGB -> 冻结 V-JEPA -> 目标 logits -> 冻结闭环控制
```

它同时比较修复训练后的旧 reader、轻量池化 reader 和读取原生 tokens 的同构轻量
reader。旧 V3.2 诊断保留在同一包内，但不参加正式模型选择。

- `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
- `config/experiment.json`：唯一机器可读科学事实源；
- `CLAUDE.md`：服务器 Agent 的执行边界；
- `src/` 与 `tests/`：参考实现和核心科学合同测试。

## 最短流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa_v3_2_1 generate-data
python3 -m switchdoor_action_jepa_v3_2_1 verify-data

python3 -m switchdoor_action_jepa_v3_2_1 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size "$CACHE_BATCH" --splits train selection

python3 -m switchdoor_action_jepa_v3_2_1 train \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --device cuda --output-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa_v3_2_1 diagnose-legacy \
  --legacy-v3-2-base /path/to/v3.2/experiment \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --device cuda --output artifacts/legacy_diagnostics.json

python3 -m switchdoor_action_jepa_v3_2_1 select \
  --checkpoint-dir artifacts/checkpoints \
  --output artifacts/selection_receipt.json

python3 -m switchdoor_action_jepa_v3_2_1 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size "$CACHE_BATCH" --splits confirmation \
  --checkpoint-dir artifacts/checkpoints \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --selection-receipt artifacts/selection_receipt.json

python3 -m switchdoor_action_jepa_v3_2_1 confirm \
  --checkpoint-dir artifacts/checkpoints \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --selection-receipt artifacts/selection_receipt.json \
  --device cuda --output artifacts/confirmation_report.json
```

以 `python3 -m switchdoor_action_jepa_v3_2_1 --help` 和各子命令 `--help` 为实际参数
入口。缓存 batch、设备、并行、依赖和路径属于服务器适配项；数据合同、reader、训练
预算、selection winner、confirmation 隔离和资格规则不得改变。

confirmation 的三臂直接分类只是冻结后的描述性结果。只有 selection receipt 中已
确定的 winner 可以运行闭环；confirmation 不能反过来改变 winner。

`diagnose-legacy` 只复核旧 checkpoint、微型过拟合和旧 T7 延长训练。它的输出是
development-only，不进入 selection metric，不能改变 winner，也不能满足任何资格门。
