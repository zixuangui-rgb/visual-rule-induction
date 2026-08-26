# 服务器 Claude Code 交接

先读 `EXPERIMENT_PROTOCOL.zh.md` 和 `config/experiment.json`。上一版产生的
`baseline_accuracy: 50.00%` 已作废，不得复用。

## 执行

1. 在服务器已有原始实验目录中找到两份源 `experiment.json`、两份
   `confirmation_summary.json`、三份 J2b `confirmation/query_only` 结果和三份 J2h
   `confirmation/RR` 结果；以 JSON 身份字段和 summary 绑定为准，不只按文件名猜测。
2. 若 evaluation JSON 或 summary 不存在、但原 prediction tensor 存在，调用原 J2b/J2h
   evaluator 重新生成；不要训练或重新选择 checkpoint，不要手工改写 JSON。
3. 将两份配置、两份 summary 和六份结果传给本包 `replay`。本包从逐 root 数组重算两个值
   并生成内部 receipt。
4. 只传回 `PREDICTOR_STANDARD_BASELINES.md`。

## 不可改变

- J2b 的三个 seed、collapsed action control、128 roots 和 strict nearest-target 指标；
- J2h 的三个 RR lineage、history-masked open-loop control、128 roots、512 pairs/lineage 和
  strict pass/block assignment 指标；
- 原 source evaluator 的 tie、缺失和失败处理；
- 两份冻结 confirmation summary 的 SHA-256 及其对六份结果的来源绑定；
- 两项分别聚合，不跨实验平均；
- 最终两行字段与四位百分比格式；
- 禁止硬编码预期数值，禁止回传上一版 50%。
- `--result-json` 与 `--output` 必须是彼此不同、且不与任何输入重合的专用输出路径。

## 可以适配

服务器可调整路径、环境、依赖、缓存和调用原 evaluator 的方式。原始结果目录结构不同可以
手动定位这些 JSON；不得改写其科学字段来通过校验。

若任何固定源文件无法恢复，明确报告缺失项，不生成看似正式的数字。
