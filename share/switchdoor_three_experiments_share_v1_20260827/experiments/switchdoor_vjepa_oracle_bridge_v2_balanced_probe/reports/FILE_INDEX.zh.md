# J0.5 v2 文件索引

## 先看这些

- `../EXPERIMENT_PROTOCOL.zh.md`：事前科学协议；
- `../config/experiment.json`：机器可读科学事实源；
- `FINAL_RESULTS.zh.md`：最终结果与结论边界；
- `PROTOCOL_DEVIATIONS.zh.md`：实现与事前简写之间的差异及因果限制；
- `STRICT_AUDIT.zh.md`：独立重算与完整性复核；
- `EXECUTION_RECORD.json`：运行环境、顺序、分母和关键哈希；
- `FINAL_ARTIFACT_MANIFEST.json`：最终派生特征和静态结果的归档身份；
- `audits/confirmation.json`：正式确认集有效性审计；
- `analysis/confirmation.json`：正式 root-bootstrap 统计。

## 数据

- `../data/roots/probe_train.jsonl`：512 个 probe train roots；
- `../data/roots/probe_selection.jsonl`：128 个 probe selection roots；
- `../data/roots/probe_confirmation.jsonl`：冻结后 128 个静态确认 roots；
- `../data/manifests/*.jsonl`：逐图标签、context、PNG 身份和路径；
- `../data/layouts/dev.jsonl`：32 个 bridge dev roots；
- `../data/layouts/confirmation.jsonl`：128 个 bridge confirmation roots。

## 模型产物

- `../artifacts/probe_heads/probe_artifact_manifest.json`：三个新 head 的 step
  与 SHA；
- `../artifacts/probe_heads/seed_*.pt`：三个平衡 probe；
- `../artifacts/scientific_freeze.json`：confirmation 前的 config+src 冻结；
- `../artifacts/probe_features/*.npy`：冻结 V-JEPA 的 7×7 float16 特征。

## 原始结果

- `../results/canonical_smoke.jsonl`：128 行集成 smoke；
- `../results/dev.jsonl`：1024 行 bridge dev；
- `../results/confirmation.jsonl`：4096 行正式 bridge confirmation；
- `../results/probe_training/seed_*/training.json`：逐 seed 训练 trace；
- `../results/probe_training/probe_confirmation/summary.json`：新旧静态配对摘要；
- `../results/probe_training/probe_confirmation/seed_*/`：逐样本静态预测。

## 审计与解释

- `audits/dev.json`、`audits/confirmation.json`：正式有效性检查；
- `analysis/dev.json`、`analysis/confirmation.json`：预定义统计；
- `POSTHOC_DIAGNOSTICS.json`：解盲后的失败定位，只作解释；
- `PROTOCOL_DEVIATIONS.zh.md`：不使结果失效的状态采样归因限制；
- `STRICT_AUDIT.zh.md`：冻结、分母、泄漏、特征和统计的独立审计；
- `BRIDGE_PLAN_REVIEW.zh.md`：历史设计审查，已由正式协议取代冲突部分。

缓存目录只用于节省重复 V-JEPA 编码时间，不是结论的唯一证据源。
