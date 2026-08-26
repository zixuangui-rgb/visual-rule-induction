# Rule-conditioned Predictor：机制盲结构 baseline v1

状态：**实验包；尚无服务器正式结果。**

本包只补一个结构参照数：在机制敏感的 `same_color / cross_color` 配对上，一个看不到
规则、对 pair 两端复用同一输出的动作条件预测器，有多少 endpoint 被分到正确的下一视觉
latent。它不重复完整的 rule-conditioned 实验，也不返回第二个性能指标。

因为 blind pair 两端的实际输入和确定性预测相同，这个数在无 tie、无模型失败时必为 50%。
因此它只是一条 chance reference，同时检查真实 blind 运行是否发生泄漏、tie 或失败；它
不是 matched-model 增益，也不是一项独立的 predictor 质量证明。

```text
输入：当前 public visual latent + candidate action + 恒为零的 rule channel
输出：下一 public visual latent
唯一结果：rule-blind counterfactual endpoint assignment accuracy
```

科学合同见 `EXPERIMENT_PROTOCOL.zh.md`，机器事实源是 `config/experiment.json`，服务器交接见
`CLAUDE.md`。最终只返回：

```text
RULE_BLIND_PREDICTOR_BASELINE.md
```

该文件只有一行：

```text
baseline_accuracy: <percentage>
```

逐样本预测、root 聚合、置信区间、数据与模型身份、运行记录和审计结果全部留在服务器。

## 原始数据优先

服务器先寻找与本协议完全兼容的原始 prediction tensor。只有同时满足以下条件才可直接复算：

- `same_color / cross_color + open_only` 机制敏感 twins；
- pair 内当前 public latent 和 action 相同，两个真实下一 latent 不同；
- arm 确为相同 predictor backbone 的 `rule_blind`，规则通道恒为零；
- frozen encoder、预处理、latent 形状、距离定义、split、root、pair、seed 和固定分母一致；
- confirmation 没有参与训练或选择，模型失败仍在分母中。

旧 J2h、R1 或简化三分类 `Consequence` 的汇总数不能直接填入本结果。若其原始张量能被
严格转换为本协议的同一数据和模型合同，可以写薄 adapter；否则只可复用图像、latent cache
或训练基础设施，不能复用其分数。

若服务器只有数据、没有已经冻结且有 receipt 的 blind predictor，不得临时挑一个模型或训练
recipe 来制造“matched”结果。应先在独立的完整 predictor 协议中冻结该模型；本包不替它
定义模型。若本次只需要理论 chance 值，可说明理论值为 50%，但不能冒充服务器实测回传。

## 最短执行

从本目录运行：

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest
python3 -m switchdoor_rule_blind_baseline validate-config

python3 -m switchdoor_rule_blind_baseline canonicalize \
  --input <compatible_raw_arrays.npz> \
  --receipt <source_receipt.json> \
  --output artifacts/canonical_rows.jsonl

python3 -m switchdoor_rule_blind_baseline score \
  --rows artifacts/canonical_rows.jsonl \
  --output artifacts/canonical_score.json

python3 -m switchdoor_rule_blind_baseline render \
  --input <compatible_raw_arrays.npz> \
  --receipt <source_receipt.json> \
  --score artifacts/canonical_score.json \
  --output RULE_BLIND_PREDICTOR_BASELINE.md
```

`canonicalize` 的 NPZ 合同见协议。服务器原始格式不同可以增加薄 adapter；不得改变
canonical rows、唯一 metric 或 root-first 评分器。
