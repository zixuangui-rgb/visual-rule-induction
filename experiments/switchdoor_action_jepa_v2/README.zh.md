# SwitchDoor Action-JEPA v2

本包一次完成公平的 2×2 对照：

```text
                    oracle return       terminal-WIN-only Bellman
Action-JEPA+Value   jepa_oracle          jepa_terminal
Matched Direct-Q    direct_q_oracle      direct_q_terminal
```

完整科学定义见 `EXPERIMENT_PROTOCOL.zh.md`，固定数字只见
`config/experiment.json`，服务器适配边界见 `CLAUDE.md`。

## 最短流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa_v2 generate-data
python3 -m switchdoor_action_jepa_v2 verify-data

python3 -m switchdoor_action_jepa_v2 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64

python3 -m switchdoor_action_jepa_v2 train \
  --device cuda --output-dir artifacts/checkpoints

# 固定 t=20 checkpoint 与科学配置冻结并绑定后执行 confirmation：
python3 -m switchdoor_action_jepa_v2 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64 --splits confirmation \
  --checkpoint-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa_v2 confirm \
  --checkpoint-dir artifacts/checkpoints --device cuda \
  --output artifacts/confirmation_report.json
```

包内 V-JEPA loader 是参考实现。服务器可以替换兼容 loader、依赖、设备、
缓存路径和并行方式，但不得改变数据角色、2×2 条件、五个 seed、训练预算、
固定 t=20 规则、动作上限或固定评分分母。
