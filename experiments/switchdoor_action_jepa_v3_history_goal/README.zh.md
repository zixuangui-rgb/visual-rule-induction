# SwitchDoor Action-JEPA v3：跨关目标历史

本包检验一件事：模型能否把完整真实 L1 成功轨迹压缩成 context，并在权重不更新
时，用它提高 L2 新布局的控制效率。L2 比较同 checkpoint、同 query 的
`Carry context` 与 `Zero context`；L3 只作重复诊断。

科学定义见 `EXPERIMENT_PROTOCOL.zh.md`，所有固定数字见
`config/experiment.json`，服务器适配边界见 `CLAUDE.md`。

## 最短流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa_v3 generate-data
python3 -m switchdoor_action_jepa_v3 verify-data

python3 -m switchdoor_action_jepa_v3 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64

python3 -m switchdoor_action_jepa_v3 train \
  --device cuda --output-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa_v3 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64 --splits confirmation \
  --checkpoint-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa_v3 confirm \
  --checkpoint-dir artifacts/checkpoints --device cuda \
  --output artifacts/confirmation_report.json
```

包内 V-JEPA loader 是参考实现。服务器可调整依赖、loader API、设备、并行、
缓存和路径，但不能改变孪生数据、历史干预、terminal-only Bellman、固定
checkpoint、L2 主指标、分母或统计单位。
