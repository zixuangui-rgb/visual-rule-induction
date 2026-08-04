# 当前服务器 Agent 入口

当前任务是 J4A：使用固定 revision 的裸 `Qwen/Qwen3.5-9B`，从前序 JEPA 管线产生的
无答案结构化动态证据推断两字段 SwitchDoor 规则。该阶段不训练模型、不加载 adapter，
也没有性能 hard gate。

请进入：

```text
experiments/switchdoor_j4a_evidence_to_rule_v1/
```

然后依次完整阅读该目录中的：

1. `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
2. `config/experiment.json`：唯一机器可读科学事实源；
3. `README.zh.md`：运行顺序与 backend 合同；
4. `CLAUDE.md`：不可改变与允许适配的边界。

`experiments/switchdoor_rgb_model_confirmation_v1/` 是已经完成的 RGB confirmation 背景，
不是当前实验入口。不要把它、仓库根部旧协议或历史训练流程当作 J4A 条件。

服务器 Agent 可以适配模型加载 API、依赖、CUDA、设备拓扑、batch、attention kernel、
缓存、路径和调度器；必须保持 J4A 的模型身份、BF16、无权重量化、无训练边界、冻结
数据与配对条件、输入输出合同、固定评分分母、无答案内容重试和无性能硬门。
