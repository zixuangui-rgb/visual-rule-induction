# J2b/J2h 标准 baseline replay v2

## 1. 问题与边界

> 在原 J2b 单步实验和原 J2h 两步实验各自的 confirmation 数据、checkpoint、对照和指标
> 下，移除关键输入后得到的标准 baseline accuracy 分别是多少？

本包只重放两个既有对照，不训练新模型，不比较新环境，也不证明规划、规则发现或通关能力。
上一版另设的 `same/cross` endpoint 50% 与这两个原实验不同口径，禁止回传。

## 2. 两个固定 baseline

### 2.1 单步 J2b

- 源协议：`switchdoor-j2b-four-move-counterfactual-v1`；
- split/condition：`confirmation / query_only`；
- 三个固定 seed：`2026072971/2026072972/2026072973`；
- 每个 seed：128 roots，每 root 同一 current state 下查询四个 MOVE；
- 对照：`controls.collapsed`，四个分支输入同一个 action token；
- 指标：`strict_nearest_target_root_values`；tie 按原协议计错；
- 聚合：三个 seed 的完整 128-root 数组等权平均；
- 回传字段：`single_step_baseline_accuracy`。

该 baseline 检验模型不区分 action 时的四方向分配能力。J2b 本身没有显式规则输入，不能把
它写成“去除规则文本”的实验。

### 2.2 两步 J2h

- 源协议：`switchdoor-j2h-unified-mediated-composition-v1`；
- split/pipeline：`confirmation / RR`；
- 三个固定 lineage：`1/2/3`；
- 每个 lineage：128 roots、512 pass/block contrast pairs；
- 对照：`controls.history_masked_open_loop`，第一步屏蔽 history；
- 指标：`root_assignment_values` 对应的 strict pass/block assignment；
- 聚合：先在每个 root 内平均三个 lineage，再对 128 roots 等权平均；
- 回传字段：`two_step_baseline_accuracy`。

该 baseline 检验两步链拿不到历史机制证据时的严格成对分配能力。

## 3. 输入合同

`replay` 必须接收两份源 `experiment.json`、两份源 `confirmation_summary.json`、恰好三份
J2b 结果和三份 J2h RR 结果。结果 JSON 必须保留原协议写出的逐 root 数组和源标量。
评分器会核对：

- schema、protocol、split、condition/pipeline、seed/lineage；
- root、quartet/pair 数和完整 seed/lineage 集；
- J2b 的 collapsed control 与 J2h 的 history-masked control 身份；
- 逐 root 数组有限、位于 `[0,1]`，且重算均值等于源标量；
- J2h 三个 lineage 的 root 顺序完全相同；
- J2b checkpoint SHA 与 J2h 同一 RR checkpoint 身份字段合法；
- 两份 summary 的冻结 SHA-256，以及 J2b 完整嵌入记录/J2h 原始文件 SHA 与六份结果一致；
- 输入文件互不重复，文件 SHA 写入服务器内部结果。

若服务器只有 prediction tensor，应先运行原协议 evaluator。不得用新写的近似评分器、文档
汇总值、理论机会率或手工 JSON 代替原 evaluation JSON。

## 4. 唯一回传

最终文件 `PREDICTOR_STANDARD_BASELINES.md` 只能包含：

```text
single_step_baseline_accuracy: NN.NNNN%
two_step_baseline_accuracy: NN.NNNN%
```

模板中的 `NN.NNNN%` 只表示格式，不是合法结果。两个值均由逐 root 数组重算并保留四位小数。
内部 JSON、哈希、路径、解释、区间和其他指标不得进入回传文件。

## 5. 无效与结论边界

缺少固定 seed/lineage、逐 root 数组不完整、源标量不一致、协议身份错误或重复文件时 fail
closed，不生成正式 Markdown。低分或零分是合法结果。

`replay` 启动时清理两个显式输出路径中的旧文件，且禁止输出路径与任何输入重合；因此失败
运行不会遗留一个可被误传为本次结果的旧 Markdown。

两个数只分别解释 J2b 的 action-collapsed 对照值和 J2h 的 history-masked 对照值；二者环境、
任务与指标不同，不能相互平均，也不能与上一版 50% endpoint 结构参照混用。
