# J2b/J2h 标准 baseline replay v2

状态：**修正版实验包；上一版 `same/cross = 50%` 结果作废。**

本包从服务器已有的逐 root confirmation evaluation JSON 重新计算两个数：

| 原实验 | baseline | 唯一结果 |
|---|---|---|
| 动作条件单步预测器 J2b | 四个 MOVE 分支折叠为同一个 action token | strict nearest-target accuracy |
| 历史中介两步预测器 J2h | RR 第一步屏蔽 history | strict pass/block assignment accuracy |

它不训练、不重新推理，也不返回 50% 结构参照。若服务器只有更底层 prediction tensor，
先用原 J2b/J2h evaluator 生成对应 evaluation JSON，再运行本包。

## 运行

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest
python3 -m switchdoor_predictor_baselines validate-config

python3 -m switchdoor_predictor_baselines replay \
  --j2b-config <j2b_experiment.json> \
  --j2h-config <j2h_experiment.json> \
  --j2b-summary <j2b_confirmation_summary.json> \
  --j2h-summary <j2h_confirmation_summary.json> \
  --j2b-result <query_only_seed_1.json> \
  --j2b-result <query_only_seed_2.json> \
  --j2b-result <query_only_seed_3.json> \
  --j2h-result <rr_lineage_1.json> \
  --j2h-result <rr_lineage_2.json> \
  --j2h-result <rr_lineage_3.json> \
  --result-json artifacts/baseline_replay.json \
  --output PREDICTOR_STANDARD_BASELINES.md
```

服务器最终只传回 `PREDICTOR_STANDARD_BASELINES.md`。该文件严格为两行：

```text
single_step_baseline_accuracy: <percentage>
two_step_baseline_accuracy: <percentage>
```

数值必须由逐 root 数组重算，不能从文档抄写或在 adapter 中硬编码。两份源 summary 的
冻结 SHA-256 会把六份结果绑定到上游正式汇总；源文件哈希与内部重放结果留在服务器，
不进入回传 Markdown。
