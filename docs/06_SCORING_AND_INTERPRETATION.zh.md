# 评分、选择与解释

## 1. 严格解析

允许 JSON 空格和 key 顺序不同，但必须是恰好一个对象、恰好三个字段、合法枚举
值。以下全部 invalid：

- JSON 前后有解释；
- 多一个或少一个字段；
- 重复 key；
- `NaN`/Infinity；
- `"red|blue"`、`"maybe"` 等非法值；
- 输出截断。

invalid 不从分母删除，在主指标中计错，并单独报告 parse rate。

## 2. 主指标与诊断指标

主指标：

```text
full_state_exact = 三个字段同时正确 / 36
```

必须同时报告：

- agent/red door/blue door 单字段 accuracy 和 confusion；
- 两门 door-joint exact；
- 12 类联合预测分布；
- CC/CO/OC/OO 分组结果；
- 每个 layout 的结果；
- red/blue door counterfactual consistency；
- parse 错误类型；
- visual token、延迟和显存。

## 3. 反事实一致性

以红门为例，同一 layout、同一 agent、同一蓝门状态下，比较：

```text
red closed ↔ red open
```

strict pair 要求：

- 两题都能解析；
- 红门预测正确从 closed 变为 open；
- 蓝门预测不变；
- agent 预测不变。

每扇门每个 split 有 `3 layouts × 3 agent × 2 other-door-state = 18` 对。invalid
pair 仍留在 18 的固定分母。

## 4. Selection 不是最终证据

Selection 同时用于选择条件，所以 Top‑1 的 Selection 分数带有选优偏差。它只
决定哪些条件进入新布局；不能把 Selection 与 Confirmation 合并。

如果 Top‑1 与 Top‑2 只差 1–2 题，或三个 layout 上优劣方向反转，Selection
解释为 unresolved。代码仍用冻结 tie-break 生成确定 schedule，但报告不会
把它包装成确定科学结论。

## 5. Confirmation

相对 baseline 逐 layout 报告 exact count 差。若非 baseline 仅领先 1–2 题或
layout 方向反转，结论为 unresolved against baseline；若 baseline 最好，结论
为 no observed improvement；只有差距更清楚且方向不反转时，才写 observed
candidate advantage。

这些标签是结果解释，不是控制流程的门。无论属于哪类，实验均完整结束。

这里的 `legacy→operational` prompt 与 `legacy→salient` renderer 都是预注册的
整套方案变化，不是只改一句话或一个像素属性。因此描述性 main effect 只能归因
于整个 prompt/renderer package；若要定位某个具体机制，后续需另做单因素拆分。

## 6. 不做 p-value 的原因

真正独立的 layout 只有 3 个。把 36 张图或 288 次调用当作独立样本会形成伪
重复，产生虚假的窄置信区间。本轮是工程筛选：报告原始计数、逐 layout 差和
反事实诊断即可。
