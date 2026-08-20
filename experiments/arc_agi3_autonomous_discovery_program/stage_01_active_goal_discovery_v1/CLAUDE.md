# 服务器 Claude Code 执行交接

先完整阅读：

```text
README.zh.md
EXPERIMENT_PROTOCOL.zh.md
config/experiment.json
```

本包没有训练或模型调用。你的任务是根据真实服务器环境适配纯符号实现，完整运行两个
面板的 development、selection、fresh confirmation，并最终只返回一份
`STAGE_01_SERVER_RETURN.zh.md`。

## 不可静默改变的科学项

- 两个面板的名称、问题和声明边界；第二面板是 prior-conditioned Bayes-risk goal
  ordering，不是非平凡 VOI；
- 一个 `root_id` 就是一个含 L1/L2 的独立 dyad；root/dyad 数、36 cells、split 与 D4
  orbit 隔离；
- panel 独立 root banks、target twins、prior variants、权重和嵌套聚合顺序；
- layout eligibility、先验/target 与 layout rejection 的 RNG 域分离；
- 标签对称 reversal-feasible band、minimum teacher gap 及其 eligibility-conditioned 人口；
- 全部注册 arms/controls/repeats、active/progress 的形式化目标、candidate intents、tie-break；
- known dynamics/public state、private target 信息边界、事实 belief 更新语义；
- 一次只执行一个真实动作再重规划；root 内共享 per-level action cap；
- development/selection/confirmation 角色，selection 一次性选择和 fresh confirmation 时序；
- primary metrics/contrasts、失败计分、固定分母、bootstrap unit、阈值和状态机；
- 所有注册条件无论性能好坏都完整运行，不能换 seed、补困难/容易 roots 或删除失败行。

改变这些内容不是“服务器适配”，而是 protocol deviation。保留运行证据，在最终 Markdown
中标记 `CONTRACT_INVALID`，或先建立新的协议版本再运行。

## 可以按服务器现实自由适配

- Python 和依赖版本；CPU/GPU、容器、Slurm、worker 和并发拓扑；
- 数据、缓存、日志和 artifact 路径；
- shard 数量、断点恢复、压缩、SQLite/Parquet/流式评分等存储实现；
- 不改变 exact 结果的批处理、向量化和性能优化；
- 与科学语义等价的 API、序列化和兼容性修复；
- 增加定位服务器故障所需的诊断日志或小型 smoke。

不要求 clean Git、特定 GPU、单卡、固定绝对路径或全仓文件 hash。Selection 会自动记录
canonical config、协议和本包 Python 科学实现的一个最小组合 digest；所有兼容适配应在
selection 前完成，此后该 digest 必须保持不变。无关文件或 Git commit 变化会记录但不替代
这个科学冻结检查。墙钟资源可以调整；scientific action cap、registered row grid 和搜索语义
不能调整。恢复只补同一缺失 row，不能选择性重跑低分条件。

如果为了大规模运行改写 streaming/parallel runner，先用本包 tiny roots 做 golden parity：
相同 row IDs、动作、events、belief、metrics 和 score 必须一致，并在最终报告记录改动。

## 执行顺序

1. 安装、运行 tests、`validate-config` 和 `smoke`；
2. 生成/审核 development，完整运行全部 arms，用于工程调试；
3. 生成/审核 selection，完整运行并各面板冻结一次 baseline receipt；
4. 冻结所有科学实现和评分逻辑，并保留 selection rows 供最终 digest 与结果重验；
5. 在两个 selection receipt 都完成后，单独生成 fresh confirmation，审核后完整运行全部 shards；
6. 合并时检查 row grid、固定分母、D4/split、target twin、candidate identity 和 replay；
7. 运行 `score-confirmation`，保留 raw artifacts；
8. 检查最终 Markdown 的正文与末尾 JSON 同源、所有未知值有原因；
9. 最后只把 `STAGE_01_SERVER_RETURN.zh.md` 的完整内容传回，不传 zip、JSON、日志或额外说明。

性能差、active 不优于 baseline、novelty trap 或某个 qualification gate 失败都是正式结果，
不是取消后续 arms 的理由。只有泄漏、错误身份/分母/配对、非有限计算、不可 replay 或不可
恢复的运行故障可以暂停并修复。

## `runtime_metadata.json`

至少记录三类内容；没有时使用显式 `NONE` 记录：

```json
{
  "device": "server selected",
  "engineering_adaptations": [
    {"adaptation_id": "NONE", "note": "no engineering adaptations"}
  ],
  "protocol_deviations": [
    {"deviation_id": "NONE", "note": "no protocol deviations"}
  ],
  "incidents": [
    {"incident_id": "NONE", "note": "no incidents or retries"}
  ]
}
```

最终报告不是自由作文。使用 `report.py` 生成，并逐项核对
`SERVER_RETURN_TEMPLATE.zh.md`；禁止猜测缺失值或手工写有利结论。
