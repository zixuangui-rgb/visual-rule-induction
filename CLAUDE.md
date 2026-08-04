# 当前服务器 Agent 入口

当前任务不是运行仓库根部的历史训练协议。

请进入：

```text
experiments/switchdoor_rgb_model_confirmation_v1/
```

然后依次完整阅读该目录中的：

1. `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
2. `config/experiment.json`：唯一机器可读科学事实源；
3. `README.zh.md`：运行顺序与 backend 合同；
4. `CLAUDE.md`：不可改变与允许适配的边界。

仓库根部的 `visual_rule_baseline` 只作为共享的 Switch-Door 环境实现依赖。不要把根部
旧 `EXPERIMENT_PROTOCOL.zh.md`、旧 `config/experiment.json` 或历史模型训练流程当作
当前实验条件，也不要让其中的旧模型身份覆盖新实验的 runtime binding。

服务器 Agent 可以适配模型加载 API、依赖、CUDA、设备拓扑、batch、缓存、路径和
调度器；必须保持新实验的研究问题、数据冻结与新鲜性、配对条件、输入输出合同、
固定评分分母、无答案重试和无性能硬门。
