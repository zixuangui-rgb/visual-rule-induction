# SwitchDoor Action-JEPA v3.3 revision 2

本包只检验一件事：小型 GRU 能否从含噪声的真实跨关历史中找到并保留目标信息。

```text
真实事件 RGB
→ 冻结 T7 的两个目标 logits + action + factual status
→ 可训练 GRU belief
→ 冻结 Predictor / DualTargetValue
→ 固定 cycle-aware 动作选择器
```

旧 V3.2 BeliefHead hidden feature 和 greedy selector 已移除。完整科学合同见
`EXPERIMENT_PROTOCOL.zh.md`；固定值只以 `config/experiment.json` 为准；服务器适配
边界见 `CLAUDE.md`。

正式资格只来自 confirmation。`evidence_masked` 使用逐事件 common-mode
`[g,b]→[m,m]`，不会用固定零向量制造遮蔽标记；`win_only` 先 softmax T7 logits 再
把概率 belief 交给控制器。所有置信区间使用注册的 percentile bootstrap。

## 最短流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa_v3_3 generate-data
python3 -m switchdoor_action_jepa_v3_3 verify-data

python3 -m switchdoor_action_jepa_v3_3 cache-latents \
  --source-root /path/to/vjepa2 \
  --checkpoint /path/to/vjepa2.pth \
  --reader-checkpoint-dir /path/to/v3.2.1/checkpoints \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --v3-2-2-confirmation-report /path/to/v3.2.2/confirmation_report.json \
  --device cuda --batch-size 64

python3 -m switchdoor_action_jepa_v3_3 train \
  --reader-checkpoint-dir /path/to/v3.2.1/checkpoints \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --v3-2-2-confirmation-report /path/to/v3.2.2/confirmation_report.json \
  --device cuda --output-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa_v3_3 cache-latents \
  --source-root /path/to/vjepa2 \
  --checkpoint /path/to/vjepa2.pth \
  --reader-checkpoint-dir /path/to/v3.2.1/checkpoints \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --v3-2-2-confirmation-report /path/to/v3.2.2/confirmation_report.json \
  --splits confirmation --checkpoint-dir artifacts/checkpoints \
  --device cuda --batch-size 64

python3 -m switchdoor_action_jepa_v3_3 confirm \
  --checkpoint-dir artifacts/checkpoints \
  --reader-checkpoint-dir /path/to/v3.2.1/checkpoints \
  --v3-2-checkpoint-dir /path/to/v3.2/checkpoints \
  --v3-2-2-confirmation-report /path/to/v3.2.2/confirmation_report.json \
  --device cuda --output artifacts/confirmation_report.json
```

`confirm` 的完整 raw rows、诊断与 provenance receipts 只写入 `--output`；标准输出仅给
简短最终 decision、失败门、报告路径和 SHA256，避免把大规模原始行刷入终端。

V3.2.2 final report 是唯一上游资格事实源。程序会从完整 metric、CI 和 LOSO 数值重算
全部资格门，并把其中五个 seed 的 reader/controller receipts 与实际提供的 T7/V3.2
文件逐一重绑定；不再额外依赖 V3.2.1 selection receipt、旧 confirmation report 或
V3.2.1 源码目录。

服务器可以适配依赖、V-JEPA loader、GPU 拓扑、microbatch、缓存和路径。不得改变
原 V3.3 roots、target-blind L1、delay/训练预算、T7 两-logit 接口、视觉-logit-only
mask、fixed cycle-aware、fresh confirmation、固定分母或 root/dyad/LOSO 资格规则。
