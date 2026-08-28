# SwitchDoor 三项关键实验分享包

本包汇集三个已经形成独立科学合同的 SwitchDoor 实验，供代码审阅、方法讨论和后续复现：

1. RGB 状态表征；
2. 结构化规则读取器（LLM）；
3. 动作条件单步预测器。

它们来自不同实验合同，分数不能直接平均，也不构成一个已经联合训练或联合验证的系统。

## 1. 内容索引

| 目录 | 问题 | 输入 | 输出 |
|---|---|---|---|
| `experiments/switchdoor_vjepa_oracle_bridge_v2_balanced_probe/` | frozen V-JEPA latent 能否稳定恢复画面状态 | 单帧 RGB | agent、开关、门位置及门状态 |
| `experiments/switchdoor_j4c_evidence_path_comparison_v1/` | 同一个 Qwen3.5-9B 能否从不同证据接口恢复规则 | RGB 或结构化 observed/predicted evidence | 严格两字段规则 JSON |
| `experiments/switchdoor_j2b_four_move_counterfactual_v1/` | frozen Predictor 是否区分同一当前状态下的四个 MOVE | 当前视觉 latent 与 MOVE action | 下一视觉 latent |

每个目录保留原始 `README`、科学协议、机器配置、源码和测试。结果证据的包含范围见
[`EXTERNAL_DEPENDENCIES.zh.md`](EXTERNAL_DEPENDENCIES.zh.md)。

## 2. 最基本结果

| 实验 | 主结果 | 对照 | 证据状态 |
|---|---:|---:|---|
| RGB 状态表征 | 三个 seed 的七字段 exact 为 **91.70% / 98.73% / 97.46%**；agent exact 均为 **100%** | 旧 probe 七字段 exact 为 **53.22% / 47.85% / 53.61%**；agent exact 为 **54.69% / 51.86% / 54.98%** | 包内含正式报告、审计和固定分母 confirmation 结果 |
| 结构化规则读取器（LLM） | observed **88.67%**；predicted **82.42%** | direct RGB **38.28%** | 服务器报告转录；当前工作区没有原始 J4C `report.json` 和 responses，详见 `evidence/LLM_REPORTED_RESULTS.zh.md` |
| 动作条件单步预测器 | strict nearest-target **97.98%**；centered R² **0.79185** | collapsed-action **25.00%** | 包内含正式报告、逐 checkpoint 汇总和最终审计 |

`collapsed-action=25%` 是动作破坏 sanity control：四个分支收到相同 action token，结构上只能
命中四个真实后继中的一个。它不是具有竞争力的 input-matched baseline，不能单独证明完整的
状态条件物理动力学。

## 3. 建议阅读顺序

### RGB 状态表征

1. `experiments/switchdoor_vjepa_oracle_bridge_v2_balanced_probe/reports/FINAL_RESULTS.zh.md`
2. `experiments/switchdoor_vjepa_oracle_bridge_v2_balanced_probe/EXPERIMENT_PROTOCOL.zh.md`
3. `experiments/switchdoor_vjepa_oracle_bridge_v2_balanced_probe/reports/STRICT_AUDIT.zh.md`

### 结构化规则读取器（LLM）

1. `experiments/switchdoor_j4c_evidence_path_comparison_v1/README.zh.md`
2. `experiments/switchdoor_j4c_evidence_path_comparison_v1/EXPERIMENT_PROTOCOL.zh.md`
3. `experiments/switchdoor_j4c_evidence_path_comparison_v1/config/experiment.json`
4. `evidence/LLM_REPORTED_RESULTS.zh.md`

### 动作条件单步预测器

1. `experiments/switchdoor_j2b_four_move_counterfactual_v1/FINAL_RESULTS.zh.md`
2. `experiments/switchdoor_j2b_four_move_counterfactual_v1/EXPERIMENT_PROTOCOL.zh.md`
3. `experiments/switchdoor_j2b_four_move_counterfactual_v1/results/FINAL_AUDIT.json`

## 4. 快速完整性检查

在包根目录运行：

```bash
python3 verify_package.py
```

该命令只检查分享包结构、JSON/JSONL 可解析性、禁止目录和关键结果文件，不加载模型、不访问
网络，也不把通过检查解释为模型复现。

本次打包审查记录见 [`VALIDATION.zh.md`](VALIDATION.zh.md)。

## 5. 结论边界

- RGB 状态可读不等于模型理解物理机制；
- LLM 能从结构化证据恢复固定 DSL，不等于开放规则发现；
- 四方向一步预测准确不等于掌握门状态、受阻移动或长程规划；
- 三项实验尚未在同一个端到端系统中联合验证；
- 本包不是 ARC-AGI-3 结果。

