# SwitchDoor Action-JEPA v3.2：显式目标 Belief

本包只验证一条最小链路：

```text
L1 真实成功终局 -> 绿色/蓝色 belief -> 双目标 Value -> L2 新布局控制
```

v3.2 不训练视觉编码器或 Action-JEPA Predictor。每个 seed 必须复用并冻结对应的
v3.1 Predictor；本轮只分别训练 BeliefHead 和 DualTargetValue。

- `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
- `config/experiment.json`：唯一机器可读科学事实源；
- `CLAUDE.md`：服务器执行边界；
- `src/` 与 `tests/`：参考实现和核心合同测试。

## 最短流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa_v3_2 generate-data
python3 -m switchdoor_action_jepa_v3_2 verify-data

python3 -m switchdoor_action_jepa_v3_2 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64

python3 -m switchdoor_action_jepa_v3_2 train \
  --predictor-checkpoint-dir /path/to/v3.1/checkpoints \
  --device cuda --output-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa_v3_2 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64 --splits confirmation \
  --checkpoint-dir artifacts/checkpoints \
  --predictor-checkpoint-dir /path/to/v3.1/checkpoints

python3 -m switchdoor_action_jepa_v3_2 confirm \
  --checkpoint-dir artifacts/checkpoints \
  --predictor-checkpoint-dir /path/to/v3.1/checkpoints --device cuda \
  --output artifacts/confirmation_report.json
```

服务器可适配依赖、V-JEPA loader、GPU 拓扑、microbatch、缓存和路径。不得在 v3.2
重训 Predictor，不得改变数据划分、两阶段隔离、训练预算、五种 belief 条件、
RealNext/PredNext 配对、fresh confirmation、固定分母或资格规则。
