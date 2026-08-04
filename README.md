# Visual Rule Induction

本仓库当前应执行的是 SwitchDoor J4A：让固定的裸 `Qwen/Qwen3.5-9B` 读取前序
JEPA 管线产生的无答案结构化动态证据，并输出两字段规则：

- 入口：[`experiments/switchdoor_j4a_evidence_to_rule_v1/README.zh.md`](experiments/switchdoor_j4a_evidence_to_rule_v1/README.zh.md)
- 科学协议：[`experiments/switchdoor_j4a_evidence_to_rule_v1/EXPERIMENT_PROTOCOL.zh.md`](experiments/switchdoor_j4a_evidence_to_rule_v1/EXPERIMENT_PROTOCOL.zh.md)
- 服务器任务：[`experiments/switchdoor_j4a_evidence_to_rule_v1/CLAUDE.md`](experiments/switchdoor_j4a_evidence_to_rule_v1/CLAUDE.md)

J4A 固定模型 ID、revision、BF16 和无权重量化，不加载 adapter，不进行预训练、LoRA
或其他新训练，也没有性能 hard gate。服务器可以适配模型加载 API、设备拓扑、batch、
attention kernel、缓存、路径和调度方式，并如实记录实际 runtime。

`experiments/switchdoor_rgb_model_confirmation_v1/` 是已经完成的 RGB confirmation 背景，
不是当前服务器入口。仓库根部的旧训练协议和实现也只作为历史材料保留。

最短入口：

```bash
cd experiments/switchdoor_j4a_evidence_to_rule_v1
python -m pip install -e .
python -m j4a_evidence validate-config
python -m j4a_evidence audit-data
```

正式运行前请完整阅读入口目录中的文档。不得改变其中冻结的数据、配对条件、输入输出
合同、固定评分分母和结论边界。
