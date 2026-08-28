# J0.5 v2 独立完整性审计

## 审计结论

**PASS：本次正式结果科学有效。**

未发现分母缺失、split 泄漏、按 confirmation 选择 seed、性能门控、冻结后
科学源码变化或结果统计不一致。

## 独立复核范围

- config 与 `src/` 的冻结身份；
- 4864 张 probe PNG 的 SHA、确定性重渲染和像素语义；
- train / selection / confirmation 的 root、PNG 和可见 orbit 隔离；
- 三个 seed 的新旧静态配对分母和 root-bootstrap；
- bridge dev 的 1024 行与 confirmation 的 4096 行；
- 静态 confirmation、bridge dev、bridge confirmation 之间忽略未渲染
  `agent_start` 后的可见 orbit；
- V-JEPA source、checkpoint、三个 head 和关键结果文件哈希；
- 三个特征数组的 shape、dtype、有限值及其与 content-addressed cache 的
  逐行一致性；
- 无性能硬门，三个 seed 分开报告且无投票。

## 关键复核结果

- 科学冻结 bundle：
  `508b3b1f5b766ba33b8ee3693e6f809067a11d25012cb7c7fce63679e02c66e1`；
- 静态 probe：3072 / 768 / 1024 张，三个 split 互不重叠；
- bridge confirmation：128 roots × 4 rules × 8 条件-seed 组合 =
  4096 个唯一行；
- 4096 行主统计及配对区间均以 128 个 root 为独立单位，独立重算与保存结果
  完全一致；
- 正式运行后的源码合同测试：50 passed；
- 所有剩余 20 个闭环失败条件集中在 5 个 root，且失败轨迹中 agent 位置均
  正确；该聚集性已在主报告中按 root 统计，而不是误把帧当独立样本。

## 不使结果失效的限制

1. 状态采样组件同时改变了 agent 上下文和门状态边际。结果支持“平衡状态
   采样修复”，不支持更窄的“只改变 agent 位置”命题。详见
   `PROTOCOL_DEVIATIONS.zh.md`。
2. `artifacts/probe_features/extraction_summary.json` 最终只保留 confirmation
   提取摘要；train/selection 的数组、index、cache equality 和 preselection
   manifest 已独立复核。最终派生身份补记于
   `FINAL_ARTIFACT_MANIFEST.json`。
3. 通用 forbidden loader 使用包含 `agent_start` 的 full orbit，而静态图像
   实际不渲染它。本轮已用更强的 visual-orbit 口径现场复核为零重叠；后续
   版本应统一生成时和审计时的身份定义。

这些限制都不改变本次确认结果，也不构成使用已解盲 confirmation 重跑的理由。
