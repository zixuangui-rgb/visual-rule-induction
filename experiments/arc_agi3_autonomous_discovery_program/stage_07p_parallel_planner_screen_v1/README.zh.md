# Stage 7P：并行 Planner 筛选与 fresh confirmation

这是一个 **planner-only** 实验包。它冻结 Stage 7B 的 V-JEPA、P0、四头 V-cost、typed oracle
rule、环境和 guard，不做任何新训练；先在一个 development selection split 内完成 S0 离线宽筛和
S1 live selection，再用 S2 fresh roots 确认唯一 winner。

当前 `src/switchdoor_stage7p/data/experiment.json` 的 `formal_model_result=false` 表示包和参考实现本身不是服务器模型结果。
本地测试或 smoke 通过也不能升级为实验结论。

## 文档入口

- `src/switchdoor_stage7p/data/experiment.json`：唯一机器科学事实源；
- `EXPERIMENT_PROTOCOL.zh.md`：研究问题、S0/S1/S2、统计与结论边界；
- `SERVER_RUNTIME_ADAPTER.zh.md`：真实服务器模型接线和完整命令顺序；
- `CLAUDE.md`：交给服务器执行 Agent 的固定项与适配权限；
- `RESULT_CAPSULE.zh.md`：唯一允许转达的 aggregate-only 结果。

## 本地模型无关检查

在本目录运行：

```bash
uv sync --extra test
uv run switchdoor-stage7p audit-config
uv run switchdoor-stage7p smoke
uv run pytest
uv run ruff check .
```

`smoke` 只用 synthetic `NodeValue` 检查九个离线 planners；它不加载 checkpoint，不覆盖两个 online
methods，不运行 `EpisodeRunner`，也不产生正式 score。

## 服务器执行概览

```text
冻结模型身份 + 上游排除集
-> S0 selection roots/snapshots -> 服务器模型宽筛 -> family shortlist
-> S1 同 roots live episodes -> exact replay -> one challenger lock
-> lock 后生成 S2 fresh roots -> 三臂 confirmation episodes
-> exact replay + root-first score -> aggregate-only capsule
```

CLI 负责 artifact 构造、合同验证、exact replay、selection 和 scoring；它**不会**猜测服务器模型路径、
加载真实模型或伪装完成 S0/S1/S2 execution。服务器必须自行实现 `RuntimeAdapter`，并分别用 core
`OfflineScreenRunner.iter_registered_batches()` 和 `EpisodeRunner` 执行完整 screen/rosters；每个 S0
batch 从同一次 snapshot 执行同时产出 15 rows 和一个服务器私有共享节点 receipt。目前没有 `run-screen`、
`run-selection` 或 `run-confirmation` CLI。

所有 raw roots、snapshots、screen rows、S0 receipts、raw traces、RGB、latents、actions、逐 row/root
结果、score 和日志留在服务器。shortlist、selection 和 score 的唯一正式链都会重新验证完整 2,048 个
receipts；只转达由 `build-capsule` 生成并用原 score 再验证的 result capsule。完整命令、输入输出和这个
边界见 `SERVER_RUNTIME_ADAPTER.zh.md` 与 `RESULT_CAPSULE.zh.md`。
