# Visual Rule Induction

本仓库当前应执行的实验是模型无关的 Switch-Door RGB 新鲜数据确认：

- 入口：[`experiments/switchdoor_rgb_model_confirmation_v1/README.zh.md`](experiments/switchdoor_rgb_model_confirmation_v1/README.zh.md)
- 科学协议：[`experiments/switchdoor_rgb_model_confirmation_v1/EXPERIMENT_PROTOCOL.zh.md`](experiments/switchdoor_rgb_model_confirmation_v1/EXPERIMENT_PROTOCOL.zh.md)
- 服务器任务：[`experiments/switchdoor_rgb_model_confirmation_v1/CLAUDE.md`](experiments/switchdoor_rgb_model_confirmation_v1/CLAUDE.md)

该实验不在仓库中指定模型家族、参数量、训练方法、推理框架或设备。服务器在生成
confirmation 数据前，通过 runtime binding 选择并冻结实际 candidate/reference、
processor、backend 和 generation profile。

仓库根部的 `visual_rule_baseline`、旧配置和旧协议保留为历史实现与共享的
Switch-Door 执行器、renderer、数据壳生成器和解析工具；它们不是当前实验的科学入口。
当前实验只复用其中的模型无关环境代码，不读取旧实验的模型或训练配置。

最短入口：

```bash
cd experiments/switchdoor_rgb_model_confirmation_v1
python -m pip install -e ../.. -e ".[test]"
python -m rgb_model_confirmation validate-config
```

服务器可以适配 CUDA、依赖、模型 API、GPU 拓扑、路径、缓存和调度方式；不得改变
新实验目录中冻结的数据、对照、输入合同、固定分母、评分与结论边界。
