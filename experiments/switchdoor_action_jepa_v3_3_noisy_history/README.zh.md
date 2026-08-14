# SwitchDoor Action-JEPA v3.3：跨关噪声历史 Belief

本包只验证一条链路：

```text
目标盲 L1 真实交互
→ 穿过目标无关 L2 真实事件
→ 小型 GRU 提取目标 belief
→ 冻结 v3.2 Predictor / DualTargetValue 控制新布局
```

- `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
- `config/experiment.json`：唯一机器可读科学事实源；
- `CLAUDE.md`：服务器执行边界；
- `src/` 与 `tests/`：参考实现和核心合同测试。

## 最短流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa_v3_3 generate-data
python3 -m switchdoor_action_jepa_v3_3 verify-data

python3 -m switchdoor_action_jepa_v3_3 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64

python3 -m switchdoor_action_jepa_v3_3 train \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --device cuda --output-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa_v3_3 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64 --splits confirmation \
  --checkpoint-dir artifacts/checkpoints \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints

python3 -m switchdoor_action_jepa_v3_3 confirm \
  --checkpoint-dir artifacts/checkpoints \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --device cuda --output artifacts/confirmation_report.json
```

服务器可以适配依赖、V-JEPA loader、GPU 拓扑、microbatch、缓存和路径。不得改变
目标盲 L1、共同 L2 query、注册历史条件、最长 delay 主判断、冻结 v3.2 组件、fresh
confirmation、固定分母或 root/dyad 级资格规则。
其中 donor 使用互不重叠的 root dyad 统计；完整历史还必须显著优于等长的
`evidence_masked` 对照，才允许排除明显的长度/停止位置捷径并进入 V4。
