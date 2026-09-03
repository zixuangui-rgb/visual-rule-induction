# Stage 7F：低成本 Planner 快速筛选

这是一个 **planner-only、development-only** 实验包。它不训练模型，也不改变已经冻结的
V-JEPA encoder、P0 predictor、四个 V-cost heads、typed oracle rule、环境、动作空间、guard 或
episode cap。它只回答一个实际问题：在冻结的 `c0 + mean4` stack 上，下一阶段应默认使用哪个已经
实现的 planner？

本包替代耗时过长的 Stage 7B/Stage 7P 运行，不使用它们的部分分数。已有 Stage 7B roots，以及已经
生成或暴露的 Stage 7P selection/confirmation roots，只进入排除集。服务器应先在安全的原子边界停止
旧作业；停止动作本身不由本地代码假装完成。

## 最小三段漏斗

| 阶段 | 数据 | 候选 | 固定分母 | 决策 |
|---|---:|---:|---:|---|
| F0 离线筛选 | 8 roots、128 snapshots | 9 static planners | 1,152 rows | 每个 family 留 1 个 |
| F1 小规模闭环 | 同 8 development roots | 2 anchors + 5 challengers | 112 episodes | challengers 中锁 top 2 |
| F2 fresh 确认 | 16 预先固定的 fresh roots | H3 + top 2 | 96 episodes | 选 development default |

F2 roots 与 F0/F1 roots 必须在任何 Stage 7F 模型调用前一起生成并锁定；只有 F2 的三臂 roster 等
F1 top-2 lock 后才生成。这样既保留真正的 fresh confirmation，也不允许根据 F1 结果磨 confirmation
样本。

相对 Stage 7P，本包的主要降本来自更小的固定分母、单 seed、共享 prefix trie、逐边 `advance`，以及
不为每个预测 latent 做 CPU copy/hash。所有逻辑 node budget 仍按方法独立计数；缓存和 batching
只能减少物理执行，不能改变 planner 可见信息。

## 文件入口

- `src/switchdoor_stage7f/data/experiment.json`：唯一机器科学事实源；
- `EXPERIMENT_PROTOCOL.zh.md`：变量、分母、选择规则、统计和结论边界；
- `SERVER_RUNTIME_ADAPTER.zh.md`：真实模型接线与完整执行顺序；
- `CLAUDE.md`：交给服务器执行 Agent 的任务说明；
- `config/runtime.example.json`：可适配的环境配置示例，不是科学条件。

## 本地模型无关验证

在本目录运行：

```bash
uv sync --extra test
uv run switchdoor-stage7f audit-config
uv run pytest
uv run ruff check .
uv build
```

这些检查只证明协议、生成器、planner 接口、exact replay 和打包可运行，不是模型实验结果。源码中的
`formal_model_result=false` 永远不应被服务器运行改写。

## 服务器最终可转达内容

服务器私有保存 roots、snapshots、RGB、latents、逐 decision/row/root traces 和日志。只转达由
`score-f2` 生成的 aggregate-only `development_report.json`，其中包含 provenance hashes、固定分母、
F0 winners、F1 top 2、F2 root-first 与 mapping 分层汇总、配对区间、明确标为 `f2_only` 的 compute
ledger、最终 development winner 和 claim boundary。F0 的物理 compute rows 留在服务器供运行诊断，
不混写成整个实验的总耗时。

online feedback 的非有限/非法输出会作为独立 incident 进入该报告；它不会被静默当作一次正常状态
更新，也不会在真实动作已经执行后伪造追溯 fallback。

这个结果只选择当前冻结 `c0` SwitchDoor stack 的开发默认 planner；它不是正式 superiority 试验，
不能证明 ARC-AGI-3 泛化、JEPA 因果优势、`c1/c2` robustness 或开放规则发现。
