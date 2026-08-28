# Switch-Door J0.5 v2：平衡 Probe 后的本地桥接复验

本目录保留 J0.5 v1 的闭环与评分合同，只更换 probe 状态采样组件，主要修复
旧训练数据中“agent 永远位于开关上”的结构捷径。新版还把四种红蓝门状态
组合从 `1:2:2:1` 均衡为 `1:1:1:1`；因此严格结论是“平衡状态采样修复”
有效，而不是“只有 agent 位置发生改变”。

科学协议见 [`EXPERIMENT_PROTOCOL.zh.md`](EXPERIMENT_PROTOCOL.zh.md)。所有正式
数量、种子、模型身份和训练超参数以
[`config/experiment.json`](config/experiment.json) 为机器事实源。

预定本地流程：

```text
生成 probe_train / probe_selection 平衡图片并做像素审计
→ 提取同一冻结 V-JEPA 特征
→ 用同容量和同超参数训练三个新 probe
→ 运行闭环 dev
→ 冻结配置、源码和新 head 身份
→ 生成 probe_confirmation 与闭环 confirmation
→ 新旧 head 静态配对评估
→ 新 head 四条件闭环确认
→ 审计、统计和结果报告
```

J0.5 v1 保持在相邻目录
`switchdoor_vjepa_oracle_bridge_v1`，不得被本实验覆盖。

本实验只在本地运行，没有性能硬门。

## 已完成状态

本轮已于 2026-07-29 完整运行并通过确认集审计：

- 静态 probe confirmation：128 roots、1024 张图；
- 闭环 confirmation：128 roots、4096/4096 行；
- 新 probe 的 agent exact：三个 seed 均为 100%；
- visual full 四规则全成功：99.22% / 100% / 99.22%；
- visual state-only 四规则全成功：96.09% / 99.22% / 97.66%。

优先阅读：

- [`reports/FINAL_RESULTS.zh.md`](reports/FINAL_RESULTS.zh.md)：结果与解释；
- [`reports/PROTOCOL_DEVIATIONS.zh.md`](reports/PROTOCOL_DEVIATIONS.zh.md)：
  实现差异与因果表述边界；
- [`reports/STRICT_AUDIT.zh.md`](reports/STRICT_AUDIT.zh.md)：独立完整性复核；
- [`reports/EXECUTION_RECORD.json`](reports/EXECUTION_RECORD.json)：运行身份；
- [`reports/audits/confirmation.json`](reports/audits/confirmation.json)：有效性审计；
- [`reports/analysis/confirmation.json`](reports/analysis/confirmation.json)：完整统计；
- [`results/confirmation.jsonl`](results/confirmation.jsonl)：原始固定分母结果。

## Bridge 执行边界

- `config/experiment.json` 中三个 `probe.heads` 是新 head 身份的唯一来源。
  数据准备阶段允许其为 `pending_fixed_training`；任何 `run` 都要求三项已更新为
  `frozen_selected` 并写入真实 SHA-256。`--probe-head-dir` 只允许适配运行路径，
  不会覆盖配置中的身份哈希。
- `generate`、`audit` 和 `freeze` 均可重复传入
  `--forbidden-root-file FILE.jsonl`。每个文件必须逐行含顶层
  `world_spec`；程序按 `canonical_orbit_hash` 排除其布局。运行 dev 时至少传入
  v1 dev 和 v1 confirmation；运行 confirmation 时还要传入 v2
  probe_confirmation，且 `--dev-roots` 会额外排除当前 v2 dev。
- 旧版 `offline replay` 不属于本轮单变量复验，没有 CLI 入口，也不进入证据链。
