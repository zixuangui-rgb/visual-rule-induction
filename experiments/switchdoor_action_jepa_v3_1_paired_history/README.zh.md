# SwitchDoor Action-JEPA v3.1：配对历史资格实验

本包只回答一件事：在相同 query 画面上成对提供绿色和蓝色成功历史，并让训练
目标明确要求动作选择随历史改变后，模型能否真正使用历史。

- `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
- `config/experiment.json`：唯一机器可读科学事实源；
- `CLAUDE.md`：服务器执行边界；
- `src/` 与 `tests/`：可运行参考实现和核心合同测试。

## 最短流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa_v3_1 generate-data
python3 -m switchdoor_action_jepa_v3_1 verify-data

python3 -m switchdoor_action_jepa_v3_1 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64

python3 -m switchdoor_action_jepa_v3_1 train \
  --device cuda --output-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa_v3_1 cache-latents \
  --source-root /path/to/vjepa2 --checkpoint /path/to/vjepa2.pth \
  --device cuda --batch-size 64 --splits confirmation \
  --checkpoint-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa_v3_1 confirm \
  --checkpoint-dir artifacts/checkpoints --device cuda \
  --output artifacts/confirmation_report.json
```

服务器可调整依赖、V-JEPA loader、设备、并行、microbatch、缓存和路径。不得改变
孪生配对、四个 arm、损失语义、训练预算、fresh confirmation、固定分母、统计单位
或预注册 A1→A2 判断层级。
