# 代码—文档对应表

| 科学合同 | 实现 | 自动检查 |
|---|---|---|
| 模型、因子、样本量、无门控 | `config/protocol.json`, `protocol.py` | `test_protocol.py` |
| 6 layout、完整 12 状态 | `contracts.py`, `dataset.py` | `test_dataset_and_renderer.py` |
| 448/896 原生绘制 | `renderer.py`, `renderers.json` | renderer/data tests |
| 开关 halo、门局部翻转 | `renderer.py`, `dataset.py`, `audit.py` | full pixel audit |
| public/private 隔离 | `dataset.py`, `audit.py` | leakage tests |
| 配对平衡 schedule | `dataset.build_schedule` | schedule tests |
| Qwen BF16/thinking-off | `backend.py` | server preflight + telemetry |
| 视觉 grid/token 操作检查 | `backend.py`, `pipeline.py` | mock + formal preflight |
| 严格 JSON/固定分母 | `scoring.py` | parser/scoring tests |
| Selection 排名/Top‑2 | `scoring.py`, `pipeline.py` | ranking + pipeline tests |
| 72/108 Confirmation | `pipeline.py` | both-path pipeline tests |
| 低分不停止 | `pipeline.py` | constant-output full pipeline |
| 不可覆盖 raw/resume | `common.py`, `pipeline.py` | resume test |
| 自动报告 | `reporting.py` | pipeline/report tests |
| 交付完整性 | `scripts/verify_package.py` | package verification |

## 入口

```text
python -m switchdoor_state_eval validate-protocol
python -m switchdoor_state_eval prepare
python -m switchdoor_state_eval audit
python -m switchdoor_state_eval cache-model
python -m switchdoor_state_eval run-all
python -m switchdoor_state_eval report
python -m switchdoor_state_eval mock-smoke
```

`run-all` 是正式模型唯一推荐入口。服务器不应重写第二套 scorer、selector 或
报告器。
