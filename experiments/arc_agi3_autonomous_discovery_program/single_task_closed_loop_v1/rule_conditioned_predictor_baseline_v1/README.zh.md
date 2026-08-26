# J2b/J2h 标准 baseline 现场测量 v3

本包在服务器上从冻结数据和冻结 checkpoint 产生原始预测，并现场计算两个标准 baseline：

- `single_step_baseline_accuracy`：J2b 单步 action-collapsed、strict-nearest accuracy；
- `two_step_baseline_accuracy`：J2h 两步 history-masked、strict pass/block accuracy。

这不是历史结果重放。测量过程不得读取或采用既有 `results`/evaluation JSON、
`confirmation_summary`、Markdown 报告或其中的分数。严格绑定到同一冻结数据、样本顺序、
checkpoint 和干预条件的底层 raw prediction tensor 可以作为推理缓存；绑定不能验证时必须重新前向。

## 运行

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_predictor_baselines measure \
  --j2b-root <J2b源实验根目录> \
  --j2h-root <J2h源实验根目录> \
  --device <服务器设备> \
  --batch-size <批大小> \
  --result-json artifacts/fresh_measurement.json \
  --output PREDICTOR_STANDARD_BASELINES.md
```

服务器可以适配根目录下的实际路径、依赖、设备和 batch size，但不能改变 checkpoint、数据、
固定 seed/lineage、干预、评分规则或聚合顺序。

最终只回传 `PREDICTOR_STANDARD_BASELINES.md`，其内容严格为：

```text
single_step_baseline_accuracy: <percentage>
two_step_baseline_accuracy: <percentage>
```

`--result-json` 是服务器内部测量凭据，不进入最终回传。
