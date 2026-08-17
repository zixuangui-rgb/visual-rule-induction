# SwitchDoor Action-JEPA V3.2.2：Cycle-Aware Controller

本包只确认一件事：保持全部模型不变，把无记忆 `greedy` 动作选择器换成预先固定的
`cycle_aware`，能否在全新地图上稳定改善正式的 PredictedNext 控制链。

```text
事实 WIN RGB -> 冻结 T7 reader -> 冻结 Predictor / DualTargetValue
                                      -> greedy（对照）
                                      -> cycle_aware（唯一处理）
```

这里没有训练、调参或 reader 重选。`cycle_aware` 只记住当前真实画面下各动作已经实际
执行了多少次，优先尝试次数最少的动作，再按冻结模型分数选择。

- `EXPERIMENT_PROTOCOL.zh.md`：人类可读科学协议；
- `config/experiment.json`：唯一机器可读科学事实源；
- `CLAUDE.md`：服务器 Agent 的执行边界；
- `src/` 与 `tests/`：参考实现与核心合同测试。

## 最短流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa_v3_2_2 generate-data
python3 -m switchdoor_action_jepa_v3_2_2 verify-data

python3 -m switchdoor_action_jepa_v3_2_2 cache-latents \
  --source-root /path/to/vjepa2 \
  --checkpoint /path/to/vjepa2.pth \
  --reader-checkpoint-dir /path/to/v3.2.1/checkpoints \
  --v32-checkpoint-dir /path/to/v3.2/checkpoints \
  --selection-receipt /path/to/v3.2.1/selection_receipt.json \
  --source-confirmation-report /path/to/v3.2.1/confirmation_report.json \
  --device cuda --batch-size 64

python3 -m switchdoor_action_jepa_v3_2_2 confirm \
  --v321-base /path/to/v3.2.1/experiment \
  --reader-checkpoint-dir /path/to/v3.2.1/checkpoints \
  --v32-checkpoint-dir /path/to/v3.2/checkpoints \
  --selection-receipt /path/to/v3.2.1/selection_receipt.json \
  --source-confirmation-report /path/to/v3.2.1/confirmation_report.json \
  --device cuda --output artifacts/confirmation_report.json
```

以模块及子命令的 `--help` 为实际参数入口。路径、batch、设备、并行和依赖版本允许
按服务器环境适配；fresh 数据、冻结模型身份、两个控制器、完整配对网格、固定分母和
资格规则不得改变。

最终报告必须同时给出主比较、原 V3.2.1 机制门、fresh reader 检查、LOSO、图上限与
循环诊断。只有全部门通过才允许 V3.3 使用“冻结 T7 两 logits + cycle-aware”。
